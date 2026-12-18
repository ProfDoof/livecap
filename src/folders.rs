//! Where livecap keeps its files for this user.
//!
//! Models, the log and other large files go in the local data folder: on
//! Windows `%LOCALAPPDATA%\livecap\data`, which stays on this computer,
//! rather than roaming AppData, which profiles that roam copy to a server at
//! every sign-out (TranslateGemma alone is 8.4 GB). On macOS both are
//! `~/Library/Application Support/livecap`. The window's settings stay
//! where eframe keeps them, in the roaming folder, as settings should.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use directories::ProjectDirs;

fn dirs() -> Result<ProjectDirs> {
    ProjectDirs::from("", "", "livecap").context("could not find a data folder for this user")
}

/// The local data folder itself, for files such as the log.
pub fn local_root() -> Result<PathBuf> {
    Ok(dirs()?.data_local_dir().to_path_buf())
}

/// `name` inside the local data folder. Earlier versions kept it in the
/// roaming folder; if it is still there, it is moved, once.
pub fn local(name: &str) -> Result<PathBuf> {
    let dirs = dirs()?;
    Ok(moved_once(&dirs.data_dir().join(name), &dirs.data_local_dir().join(name)))
}

/// Where a folder is to be used: `new`, after moving `old` there if only
/// `old` exists. If it cannot be moved (another volume, a file in use by a
/// copy still running), `old` keeps being used, and the move is tried again
/// next time.
fn moved_once(old: &Path, new: &Path) -> PathBuf {
    if old == new || new.exists() || !old.exists() {
        return new.to_path_buf();
    }
    let parent = new.parent().expect("a folder inside the data folder");
    match std::fs::create_dir_all(parent).and_then(|()| std::fs::rename(old, new)) {
        Ok(()) => new.to_path_buf(),
        Err(e) => {
            eprintln!("Could not move {} to {}: {e}. Using it where it is.", old.display(), new.display());
            old.to_path_buf()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_roaming_folder_is_moved_once_and_never_over_a_local_one() {
        let base = std::env::temp_dir().join(format!("livecap-folders-{}", std::process::id()));
        let (old, new) = (base.join("roaming/models"), base.join("local/data/models"));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("model.bin"), "x").unwrap();
        assert_eq!(moved_once(&old, &new), new);
        assert!(new.join("model.bin").exists() && !old.exists());
        // Both there: the local one wins and the roaming one is left alone.
        std::fs::create_dir_all(&old).unwrap();
        assert_eq!(moved_once(&old, &new), new);
        assert!(old.exists());
        // Neither there: the local one, to be made.
        let (gone, fresh) = (base.join("roaming/none"), base.join("local/none"));
        assert_eq!(moved_once(&gone, &fresh), fresh);
        std::fs::remove_dir_all(&base).unwrap();
    }
}
