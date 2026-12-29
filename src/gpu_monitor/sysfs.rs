//! Finds graphics cards in sysfs, and reads those of AMD's driver there.

use std::{
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};

use super::DrmCard;
use crate::draw_policy::GpuReading;

/// A card whose driver reports the use of the whole card, and how to ask it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Device {
    /// Through the files in this folder.
    Amd(PathBuf),
    /// Through NVML, which finds it by its place on the PCI bus.
    Nvidia { bus_id: String },
}

impl Device {
    /// `folder` is the card's `device` folder.
    fn at(folder: PathBuf) -> Option<Self> {
        // Only AMD's driver has this file. NVIDIA cards run by the open
        // `nouveau` driver report nothing.
        if read_number::<u64>(&folder.join("mem_info_vram_total")).is_some_and(|total| total > 0) {
            return Some(Self::Amd(folder));
        }
        let properties = fs::read_to_string(folder.join("uevent")).ok()?;
        let property = |name: &str| {
            properties
                .lines()
                .find_map(|line| line.strip_prefix(name)?.strip_prefix('='))
        };
        (property("DRIVER")? == "nvidia").then_some(())?;
        Some(Self::Nvidia {
            bus_id: property("PCI_SLOT_NAME")?.to_owned(),
        })
    }
}

/// The device of `card`, or without one the only device there is under `drm`,
/// which is `/sys/class/drm` outside tests.
///
/// If `card` itself reports nothing, no other card is taken instead: cullr does
/// not draw with it.
pub(super) fn find_device(drm: &Path, card: Option<&DrmCard>) -> Option<Device> {
    let device_folder = |card: &DrmCard| drm.join(&card.0).join("device");
    if let Some(card) = card {
        return Device::at(device_folder(card));
    }
    let mut devices = fs::read_dir(drm)
        .ok()?
        .filter_map(|entry| DrmCard::from_name(entry.ok()?.file_name().to_str()?))
        .map(|card| device_folder(&card))
        // A card that sleeps does not draw the desktop, and should go on
        // sleeping. Reading its state does not wake it.
        .filter(|folder| !is_asleep(folder))
        .filter_map(Device::at);
    devices.next().filter(|_| devices.next().is_none())
}

fn is_asleep(folder: &Path) -> bool {
    fs::read_to_string(folder.join("power/runtime_status"))
        .is_ok_and(|status| status.trim() == "suspended")
}

pub(super) fn read_amd(folder: &Path) -> GpuReading {
    let total_vram =
        read_number::<u64>(&folder.join("mem_info_vram_total")).filter(|total| *total > 0);
    let used_vram = read_number::<u64>(&folder.join("mem_info_vram_used"));
    GpuReading {
        free_vram: total_vram
            .zip(used_vram)
            .and_then(|(total, used)| total.checked_sub(used)),
        total_vram,
        busy_percent: read_number(&folder.join("gpu_busy_percent")).filter(|busy| *busy <= 100),
    }
}

fn read_number<T: FromStr>(path: &Path) -> Option<T> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    struct Drm(tempfile::TempDir);

    impl Drm {
        fn new() -> Self {
            let drm = Self(tempfile::tempdir().unwrap());
            // Also found next to the cards.
            fs::write(drm.0.path().join("version"), "drm 1.1.0 20060810\n").unwrap();
            drm
        }

        fn add(&self, card: &str, files: &[(&str, &str)]) -> PathBuf {
            let folder = self.0.path().join(card).join("device");
            fs::create_dir_all(folder.join("power")).unwrap();
            for (name, content) in files {
                fs::write(folder.join(name), content).unwrap();
            }
            folder
        }

        fn add_amd(&self, card: &str) -> PathBuf {
            self.add(
                card,
                &[
                    ("uevent", "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n"),
                    ("mem_info_vram_total", "17163091968\n"),
                    ("mem_info_vram_used", "1073741824\n"),
                    ("gpu_busy_percent", "42\n"),
                ],
            )
        }

        fn add_nvidia(&self, card: &str) -> PathBuf {
            self.add(
                card,
                &[(
                    "uevent",
                    "DRIVER=nvidia\nPCI_CLASS=30000\nPCI_SLOT_NAME=0000:01:00.0\n",
                )],
            )
        }

        fn add_intel(&self, card: &str) {
            self.add(
                card,
                &[("uevent", "DRIVER=i915\nPCI_SLOT_NAME=0000:00:02.0\n")],
            );
        }

        fn find(&self, card: Option<&str>) -> Option<Device> {
            let card = card.map(|name| DrmCard::from_name(name).unwrap());
            find_device(self.0.path(), card.as_ref())
        }
    }

    fn nvidia() -> Option<Device> {
        Some(Device::Nvidia {
            bus_id: "0000:01:00.0".to_owned(),
        })
    }

    #[test]
    fn the_known_card_is_used_whatever_else_there_is() {
        let drm = Drm::new();
        let amd = drm.add_amd("card0");
        drm.add_nvidia("card1");
        drm.add_intel("card2");

        assert_eq!(drm.find(Some("card0")), Some(Device::Amd(amd)));
        assert_eq!(drm.find(Some("card1")), nvidia());
        // Not another card in its place, even if only one is left.
        assert_eq!(drm.find(Some("card2")), None);
        assert_eq!(drm.find(Some("card7")), None);
    }

    #[test]
    fn an_unknown_card_is_only_guessed_when_there_is_one_to_read() {
        let drm = Drm::new();
        assert_eq!(drm.find(None), None);

        drm.add_intel("card0");
        assert_eq!(drm.find(None), None);

        drm.add_nvidia("card1");
        // An output, whose `device` is the card, is not a second card.
        drm.add_nvidia("card1-DP-1");
        assert_eq!(drm.find(None), nvidia());

        drm.add_amd("card2");
        assert_eq!(drm.find(None), None);
    }

    #[test]
    fn a_sleeping_card_is_not_guessed() {
        let drm = Drm::new();
        let status = drm.add_nvidia("card1").join("power/runtime_status");

        fs::write(&status, "suspended\n").unwrap();
        assert_eq!(drm.find(None), None);

        fs::write(&status, "active\n").unwrap();
        assert_eq!(drm.find(None), nvidia());
    }

    #[test]
    fn cards_without_a_known_driver_report_nothing() {
        let drm = Drm::new();
        drm.add(
            "card0",
            &[("uevent", "DRIVER=nouveau\nPCI_SLOT_NAME=0000:01:00.0\n")],
        );
        drm.add("card1", &[("uevent", "DRIVER=nvidia\n")]);
        drm.add("card2", &[("uevent", "")]);
        drm.add("card3", &[]);
        drm.add("card4", &[("mem_info_vram_total", "0\n")]);
        drm.add("card5", &[("mem_info_vram_total", "")]);

        for card in 0..6 {
            let name = format!("card{card}");
            assert_eq!(drm.find(Some(&name)), None, "{name}");
        }
        assert_eq!(find_device(&drm.0.path().join("missing"), None), None);
    }

    #[test]
    fn amd_files_become_a_reading() {
        let folder = Drm::new().add_amd("card0");
        // The folder is gone by now, along with its owner.
        assert_eq!(read_amd(&folder), GpuReading::default());

        let drm = Drm::new();
        assert_eq!(
            read_amd(&drm.add_amd("card0")),
            GpuReading {
                free_vram: Some(17_163_091_968 - GIB),
                total_vram: Some(17_163_091_968),
                busy_percent: Some(42),
            }
        );
    }

    #[test]
    fn nonsense_in_amd_files_is_no_reading() {
        type Expected = (Option<u64>, Option<u64>, Option<u8>);
        let cases: [(&str, &str, Expected); 7] = [
            (
                "mem_info_vram_used",
                "17163091969",
                (None, Some(17_163_091_968), Some(42)),
            ),
            (
                "mem_info_vram_used",
                "-1",
                (None, Some(17_163_091_968), Some(42)),
            ),
            ("mem_info_vram_total", "0", (None, None, Some(42))),
            ("mem_info_vram_total", "lots", (None, None, Some(42))),
            (
                "gpu_busy_percent",
                "101",
                (Some(16_089_350_144), Some(17_163_091_968), None),
            ),
            (
                "gpu_busy_percent",
                "300",
                (Some(16_089_350_144), Some(17_163_091_968), None),
            ),
            (
                "gpu_busy_percent",
                "",
                (Some(16_089_350_144), Some(17_163_091_968), None),
            ),
        ];
        for (file, content, (free_vram, total_vram, busy_percent)) in cases {
            let drm = Drm::new();
            let folder = drm.add_amd("card0");
            fs::write(folder.join(file), content).unwrap();

            assert_eq!(
                read_amd(&folder),
                GpuReading {
                    free_vram,
                    total_vram,
                    busy_percent,
                },
                "{file}: {content:?}"
            );
        }
    }
}
