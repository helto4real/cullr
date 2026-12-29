//! Shortens a progressive JPEG to what a decode at an eighth of its size shows.
//!
//! A progressive JPEG spreads the 64 coefficients of every block over many scans.
//! libjpeg-turbo decodes them all, but at 1/8 it makes a single pixel out of most
//! blocks, and that takes only the first coefficient (DC). Without the scans that
//! hold nothing but the others (AC), the pixels are the same.
//!
//! Which blocks become one pixel follows from `jpeg_calc_output_dimensions` in
//! libjpeg-turbo. A component stored at half the resolution of the picture both
//! ways, like the colours of 4:2:0, is decoded to 2x2 pixels per block instead of
//! being scaled up afterwards. That takes the coefficients in rows and columns 0,
//! 1, 3, 5 and 7, so all its scans stay. The same holds for every component at
//! 1/4, and at 1/2 only row and column 4 are unused. Scans hold coefficients in
//! zigzag order, so there is nothing to leave out at those scales.
//!
//! When coefficients are missing at the end of a file, libjpeg-turbo guesses them
//! from the blocks around, and may change the first one too. So the scans left out
//! are replaced by one that says that all their coefficients are zero, which takes
//! a few bytes.
//!
//! Only files that are plain in every way are shortened. Whatever is unusual or
//! damaged as far as can be seen here is left to libjpeg-turbo as it is.

use std::ops::Range;

const SOF2: u8 = 0xC2;
const DHT: u8 = 0xC4;
const RST0: u8 = 0xD0;
const RST7: u8 = 0xD7;
const SOI: u8 = 0xD8;
const EOI: u8 = 0xD9;
const SOS: u8 = 0xDA;
const DQT: u8 = 0xDB;
const DRI: u8 = 0xDD;
const APP0: u8 = 0xE0;
const APP15: u8 = 0xEF;
const COM: u8 = 0xFE;

/// Take the scans that a decode at 1/8 does not need out of `jpeg`, in place.
/// Returns whether there were any; if not, `jpeg` is unchanged.
pub(crate) fn keep_what_an_eighth_shows(jpeg: &mut Vec<u8>) -> bool {
    let Some(cut) = Cut::find(jpeg) else {
        return false;
    };
    let mut end = 0;
    let mut kept_from = 0;
    for scan in cut.scans {
        jpeg.copy_within(kept_from..scan.start, end);
        end += scan.start - kept_from;
        kept_from = scan.end;
    }
    jpeg.copy_within(kept_from..cut.end, end);
    jpeg.truncate(end + cut.end - kept_from);
    jpeg.extend_from_slice(&cut.replacement);
    true
}

/// What to take out of a JPEG.
struct Cut {
    scans: Vec<Range<usize>>,
    /// Where the image ends. What follows is not part of it.
    end: usize,
    /// What to put there, shorter than what is taken out.
    replacement: Vec<u8>,
}

impl Cut {
    /// `None` if nothing can be left out, or if it is not certain.
    fn find(jpeg: &[u8]) -> Option<Self> {
        let mut rest = Reader { jpeg, at: 0 };
        if rest.take(2)? != [0xFF, SOI] {
            return None;
        }
        let mut frame: Option<Frame> = None;
        let mut scans = Vec::new();
        let end = loop {
            let start = rest.at;
            match rest.marker()? {
                SOF2 if frame.is_none() => frame = Some(Frame::parse(rest.segment()?)?),
                SOS => {
                    let unused = frame.as_mut()?.add_scan(rest.segment()?)?;
                    rest.skip_scan_data()?;
                    if unused {
                        // Every scan completes some coefficient by at least one
                        // bit, so there are not many of them.
                        scans.push(start..rest.at);
                    }
                }
                DHT | DQT | DRI | APP0..=APP15 | COM => {
                    rest.segment()?;
                }
                EOI => break start,
                // Most often another kind of JPEG, which says so near its start.
                _ => return None,
            }
        };
        let replacement = frame?.replacement()?;
        let removed: usize = scans.iter().map(Range::len).sum();
        (replacement.len() < removed).then_some(Self {
            scans,
            end,
            replacement,
        })
    }
}

/// Reads a JPEG marker by marker.
struct Reader<'a> {
    jpeg: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let bytes = self.jpeg.get(self.at..)?.get(..len)?;
        self.at += len;
        Some(bytes)
    }

    /// The marker that has to start here. Any number of 0xFF may precede it.
    fn marker(&mut self) -> Option<u8> {
        if self.take(1)? != [0xFF] {
            return None;
        }
        let rest = &self.jpeg[self.at..];
        let fill = rest.iter().position(|byte| *byte != 0xFF)?;
        self.at += fill + 1;
        Some(rest[fill])
    }

    /// The contents of a segment, without its length.
    fn segment(&mut self) -> Option<&'a [u8]> {
        let len = u16::from_be_bytes(self.take(2)?.try_into().ok()?);
        self.take(usize::from(len).checked_sub(2)?)
    }

    /// Skip to the marker after the data of a scan.
    fn skip_scan_data(&mut self) -> Option<()> {
        loop {
            self.at += self.jpeg[self.at..].iter().position(|b| *b == 0xFF)?;
            let start = self.at;
            // After 0xFF, a zero makes it part of the data.
            if !matches!(self.marker()?, 0 | RST0..=RST7) {
                self.at = start;
                return Some(());
            }
        }
    }
}

/// The picture as its frame header describes it.
struct Frame {
    components: Vec<Component>,
}

struct Component {
    id: u8,
    blocks: u32,
    /// Whether a decode at 1/8 needs more than the first coefficient.
    needs_ac: bool,
    /// How many low bits of each coefficient are still to come. `None` before its
    /// first scan.
    missing_bits: [Option<u8>; 64],
}

impl Frame {
    fn parse(segment: &[u8]) -> Option<Self> {
        let (&[precision, h1, h0, w1, w0, count], components) = segment.split_first_chunk()?;
        let (height, width) = (u16::from_be_bytes([h1, h0]), u16::from_be_bytes([w1, w0]));
        // Grey or three colours. Four are for print.
        if precision != 8 || height == 0 || width == 0 || !matches!(count, 1 | 3) {
            return None;
        }
        if components.len() != usize::from(count) * 3 {
            return None;
        }
        let samplings = || {
            let samplings = components.iter().skip(1).step_by(3);
            samplings.map(|sampling| (u32::from(sampling >> 4), u32::from(sampling & 15)))
        };
        if !samplings().all(|(h, v)| (1..=4).contains(&h) && (1..=4).contains(&v)) {
            return None;
        }
        let max_h = samplings().map(|(h, _)| h).max()?;
        let max_v = samplings().map(|(_, v)| v).max()?;

        let ids = components.iter().step_by(3);
        let components: Vec<_> = ids
            .zip(samplings())
            .map(|(&id, (h, v))| Component {
                id,
                blocks: (u32::from(width) * h).div_ceil(max_h * 8)
                    * (u32::from(height) * v).div_ceil(max_v * 8),
                needs_ac: max_h.is_multiple_of(h * 2) && max_v.is_multiple_of(v * 2),
                missing_bits: [None; 64],
            })
            .collect();
        let unique = |(index, component): (usize, &Component)| {
            components[..index].iter().all(|c| c.id != component.id)
        };
        components
            .iter()
            .enumerate()
            .all(unique)
            .then_some(Self { components })
    }

    /// Take note of a scan, given its header. Returns whether a decode at 1/8 can
    /// do without it, or `None` if it does not fit those before it.
    fn add_scan(&mut self, header: &[u8]) -> Option<bool> {
        let (&count, header) = header.split_first()?;
        let (ids, &[first, last, bits]) = header.split_last_chunk()?;
        let (missing_before, missing) = (bits >> 4, bits & 15);
        if count == 0 || ids.len() != usize::from(count) * 2 || missing > 13 {
            return None;
        }
        // The first coefficient has scans of its own, which may hold several
        // components. All others hold one.
        let is_dc = first == 0;
        if first > last || last > 63 || (is_dc && last > 0) || (!is_dc && count > 1) {
            return None;
        }
        let mut unused = !is_dc;
        for &id in ids.iter().step_by(2) {
            let component = self.components.iter_mut().find(|c| c.id == id)?;
            if !is_dc && component.missing_bits[0].is_none() {
                return None;
            }
            for bits in &mut component.missing_bits[usize::from(first)..=usize::from(last)] {
                let follows = match *bits {
                    None => missing_before == 0,
                    Some(bits) => bits > 0 && missing_before == bits && missing == bits - 1,
                };
                if !follows {
                    return None;
                }
                *bits = Some(missing);
            }
            unused &= !component.needs_ac;
        }
        Some(unused)
    }

    /// The end of the file, after scans that make up for those left out. `None`
    /// if the file does not hold every bit of every coefficient.
    fn replacement(&self) -> Option<Vec<u8>> {
        // Without restart markers, and with a Huffman table for the scans whose
        // only code is a single zero bit. It stands for 0xE0: this block and the
        // following ones, 2^14 plus the number in the next 14 bits, have no
        // coefficients.
        const RUN: u32 = 1 << 14;
        const RUN_BITS: u32 = 1 + 14;
        let mut jpeg = vec![0xFF, DRI, 0, 4, 0, 0];
        jpeg.extend([0xFF, DHT, 0, 20, 0x10, 1]);
        jpeg.extend([0; 15]);
        jpeg.push(0xE0);

        for component in &self.components {
            if component.missing_bits != [Some(0); 64] {
                return None;
            }
            if !component.needs_ac {
                jpeg.extend([0xFF, SOS, 0, 8, 1, component.id, 0, 1, 63, 0]);
                let bits = component.blocks.div_ceil(RUN) * RUN_BITS;
                jpeg.resize(jpeg.len() + bits.div_ceil(8) as usize, 0);
            }
        }
        jpeg.extend([0xFF, EOI]);
        Some(jpeg)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::{ptr, slice};
    use turbojpeg::{Decompressor, Image, PixelFormat, ScalingFactor, raw};

    const GREY: raw::TJSAMP = raw::TJSAMP_TJSAMP_GRAY;
    const S444: raw::TJSAMP = raw::TJSAMP_TJSAMP_444;
    const S422: raw::TJSAMP = raw::TJSAMP_TJSAMP_422;
    const S420: raw::TJSAMP = raw::TJSAMP_TJSAMP_420;
    const SAMPLINGS: [raw::TJSAMP; 7] = [
        GREY,
        S444,
        S422,
        S420,
        raw::TJSAMP_TJSAMP_440,
        raw::TJSAMP_TJSAMP_411,
        raw::TJSAMP_TJSAMP_441,
    ];

    #[test]
    fn an_eighth_looks_the_same_without_the_scans_left_out() {
        for sampling in SAMPLINGS {
            for size in [(200, 136), (333, 77), (65, 130)] {
                for quality in [30, 75, 100] {
                    for restart in [0, 1, 7] {
                        let whole = progressive(size, sampling, quality, restart);
                        let mut short = whole.clone();

                        let case = format!("{sampling} {size:?} {quality} {restart}");
                        assert!(keep_what_an_eighth_shows(&mut short), "{case}");
                        assert!(short.len() < whole.len(), "{case}");
                        assert!(eighth(&short).unwrap() == eighth(&whole).unwrap(), "{case}");
                    }
                }
            }
        }
    }

    #[test]
    fn only_the_colours_of_420_keep_their_details() {
        // Nothing but the first coefficients and what replaces the others.
        for (sampling, scans) in [(GREY, 3), (S444, 5), (S422, 5), (S420, 7)] {
            let mut jpeg = progressive((200, 136), sampling, 75, 0);

            assert!(keep_what_an_eighth_shows(&mut jpeg));

            let is_scan = |segment: &&Vec<u8>| segment[1] == SOS;
            assert_eq!(segments(&jpeg).iter().filter(is_scan).count(), scans);
        }
    }

    #[test]
    fn what_surrounds_the_picture_does_not_matter() {
        for sampling in SAMPLINGS {
            let whole = progressive((200, 136), sampling, 75, 7);
            let expected = eighth(&whole).unwrap();
            // Another JPEG where cameras put a thumbnail, and after the end.
            let mut segment = vec![0xFF, 0xE1];
            segment.extend(u16::try_from(whole.len() + 2).unwrap().to_be_bytes());
            segment.extend(&whole);
            let with_thumbnail = [&whole[..2], &segment, &whole[2..]].concat();
            let with_more_after = [&whole[..], &whole].concat();
            let with_comments = rebuild(&whole, |segments| {
                for segment in segments {
                    segment.splice(..0, [0xFF, COM, 0, 6, 0xFF, SOS, 0xFF, EOI]);
                }
            });
            let with_fill_bytes = rebuild(&whole, |segments| {
                for (index, segment) in segments.iter_mut().enumerate() {
                    segment.splice(..0, vec![0xFF; index % 4]);
                }
            });
            let mut cases = vec![
                ("thumbnail", with_thumbnail),
                ("more after the end", with_more_after),
                ("comments", with_comments),
                ("fill bytes", with_fill_bytes),
            ];
            if sampling != GREY {
                cases.push(("other order", with_colours_last(&whole)));
            }
            for (name, mut jpeg) in cases {
                assert!(keep_what_an_eighth_shows(&mut jpeg), "{name} {sampling}");
                assert!(eighth(&jpeg).unwrap() == expected, "{name} {sampling}");
            }
        }
    }

    #[test]
    fn unusual_and_incomplete_files_stay_as_they_are() {
        let whole = progressive((200, 136), S420, 75, 0);
        let frame_at = whole.windows(2).position(|b| b == [0xFF, SOF2]).unwrap();
        let patched = |at: usize, byte: u8| {
            let mut jpeg = whole.clone();
            jpeg[at] = byte;
            jpeg
        };
        let cases = [
            ("empty", Vec::new()),
            ("baseline", jpeg((200, 136), S420, 75, &[])),
            (
                "arithmetic coding",
                jpeg(
                    (200, 136),
                    S420,
                    75,
                    &[
                        (raw::TJPARAM_TJPARAM_PROGRESSIVE, 1),
                        (raw::TJPARAM_TJPARAM_ARITHMETIC, 1),
                    ],
                ),
            ),
            ("cut off", whole[..whole.len() - 2].to_vec()),
            ("12 bits", patched(frame_at + 4, 12)),
            ("four components", patched(frame_at + 9, 4)),
            ("same component twice", patched(frame_at + 13, 1)),
            ("no sampling", patched(frame_at + 11, 0)),
            ("lossless", patched(frame_at + 1, 0xC3)),
            ("hierarchical", patched(frame_at + 1, 0xC6)),
            (
                "last scan missing",
                rebuild(&whole, |segments| {
                    segments.pop();
                }),
            ),
            (
                "first details missing",
                rebuild(&whole, |segments| {
                    let first = segments.iter().position(|s| s[1] == SOS).unwrap();
                    let second = segments[first + 1..].iter().position(|s| s[1] == SOS);
                    segments.remove(first + 1 + second.unwrap());
                }),
            ),
            (
                "last scan twice",
                rebuild(&whole, |segments| {
                    segments.push(segments.last().unwrap().clone())
                }),
            ),
            (
                "height at the end",
                rebuild(&whole, |segments| {
                    segments.push(vec![0xFF, 0xDC, 0, 4, 0, 136])
                }),
            ),
            (
                "two frames",
                rebuild(&whole, |segments| {
                    let frame = segments.iter().find(|segment| segment[1] == SOF2);
                    segments.push(frame.unwrap().clone());
                }),
            ),
            (
                "bytes between segments",
                rebuild(&whole, |segments| segments[1].push(0)),
            ),
        ];
        for (name, jpeg) in cases {
            let mut short = jpeg.clone();
            assert!(!keep_what_an_eighth_shows(&mut short), "{name}");
            assert!(short == jpeg, "{name}");
        }
    }

    #[test]
    fn damaged_files_are_read_without_a_panic() {
        let whole = progressive((40, 24), S420, 50, 1);
        for at in 0..whole.len() {
            keep_what_an_eighth_shows(&mut whole[..at].to_vec());
            for byte in [0, 1, 0x7F, 0xFF, whole[at] ^ 0x11] {
                let mut damaged = whole.clone();
                damaged[at] = byte;
                keep_what_an_eighth_shows(&mut damaged);
                assert!(damaged.len() <= whole.len());
            }
        }
    }

    /// A JPEG with smooth areas, edges and noise, in the scans libjpeg uses by
    /// default. `restart` is in blocks.
    pub(crate) fn progressive(
        size: (usize, usize),
        sampling: raw::TJSAMP,
        quality: i32,
        restart: i32,
    ) -> Vec<u8> {
        let parameters = [
            (raw::TJPARAM_TJPARAM_PROGRESSIVE, 1),
            (raw::TJPARAM_TJPARAM_RESTARTBLOCKS, restart),
        ];
        jpeg(size, sampling, quality, &parameters)
    }

    fn jpeg(
        (width, height): (usize, usize),
        sampling: raw::TJSAMP,
        quality: i32,
        parameters: &[(raw::TJPARAM, i32)],
    ) -> Vec<u8> {
        let pixels: Vec<u8> = (0..width * height)
            .flat_map(|index| {
                let (x, y) = (index % width, index / width);
                let edge = if (x / 37 + y / 23).is_multiple_of(2) {
                    0
                } else {
                    120
                };
                let noise = x * 7919 % 41 + y * 104_729 % 37;
                [x % 256, y * 2 % 100 + edge, 60 + noise].map(|value| value as u8)
            })
            .collect();
        // The safe interface cannot set a restart interval.
        // SAFETY: the instance is freed once, after its last use. `pixels` holds
        // as many as the size says, and the buffer that TurboJPEG allocates is
        // copied before it is freed.
        unsafe {
            let compressor = raw::tj3Init(raw::TJINIT_TJINIT_COMPRESS as _);
            assert!(!compressor.is_null());
            for (parameter, value) in [
                (raw::TJPARAM_TJPARAM_SUBSAMP, sampling),
                (raw::TJPARAM_TJPARAM_QUALITY, quality),
            ]
            .iter()
            .chain(parameters)
            {
                assert_eq!(raw::tj3Set(compressor, *parameter as _, *value), 0);
            }
            let (mut buffer, mut len) = (ptr::null_mut(), 0);
            let result = raw::tj3Compress8(
                compressor,
                pixels.as_ptr(),
                width as i32,
                0,
                height as i32,
                raw::TJPF_TJPF_RGB as _,
                &mut buffer,
                &mut len,
            );
            assert_eq!(result, 0);
            let jpeg = slice::from_raw_parts(buffer, len as usize).to_vec();
            raw::tj3Free(buffer.cast());
            raw::tj3Destroy(compressor);
            jpeg
        }
    }

    fn eighth(jpeg: &[u8]) -> turbojpeg::Result<Vec<u8>> {
        let mut decompressor = Decompressor::new()?;
        decompressor.set_scaling_factor(ScalingFactor::ONE_EIGHTH)?;
        let size = decompressor
            .read_header(jpeg)?
            .scaled(ScalingFactor::ONE_EIGHTH);
        let mut image = Image {
            pixels: vec![0; size.width * size.height * 4],
            width: size.width,
            pitch: size.width * 4,
            height: size.height,
            format: PixelFormat::RGBA,
        };
        decompressor.decompress(jpeg, image.as_deref_mut())?;
        Ok(image.pixels)
    }

    /// The segments between the start and the end of the image, each scan with
    /// its data.
    fn segments(jpeg: &[u8]) -> Vec<Vec<u8>> {
        let mut rest = Reader { jpeg, at: 2 };
        let mut segments = Vec::new();
        loop {
            let start = rest.at;
            let marker = rest.marker().unwrap();
            if marker == EOI {
                return segments;
            }
            rest.segment().unwrap();
            if marker == SOS {
                rest.skip_scan_data().unwrap();
            }
            segments.push(jpeg[start..rest.at].to_vec());
        }
    }

    fn rebuild(jpeg: &[u8], change: impl FnOnce(&mut Vec<Vec<u8>>)) -> Vec<u8> {
        let mut segments = segments(jpeg);
        change(&mut segments);
        [&jpeg[..2], &segments.concat(), &[0xFF, EOI]].concat()
    }

    /// Move the last scan, which refines the brightness, and its Huffman table to
    /// before the scans that refine the colours.
    pub(crate) fn with_colours_last(jpeg: &[u8]) -> Vec<u8> {
        rebuild(jpeg, |segments| {
            // Both colours come with a table of their own too.
            let colours = segments.len() - 6;
            assert!(segments[colours..].iter().step_by(2).all(|s| s[1] == DHT));
            segments[colours..].rotate_right(2);
        })
    }
}
