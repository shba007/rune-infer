use std::path::{Path, PathBuf};

pub const HOME_ENV: &str = "RUNE_HOME";
pub const DEFAULT_SERVER_REL: &str = "config/server.json";
pub const DEFAULT_CATALOG_REL: &str = "config/catalog.json";

pub fn rune_home() -> std::io::Result<PathBuf> {
    if let Some(custom) = std::env::var_os(HOME_ENV).filter(|v| !v.is_empty()) {
        return Ok(absolutize(&std::env::current_dir()?, Path::new(&custom)));
    }
    Ok(user_home()?.join(".rune").join("infer"))
}

fn user_home() -> std::io::Result<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Cannot resolve the user home; set RUNE_HOME or use --config explicitly",
            )
        })
}

pub(crate) fn installed_infer_binary() -> std::io::Result<PathBuf> {
    Ok(user_home()?.join(".rune").join(if cfg!(windows) {
        "rune-infer-worker.exe"
    } else {
        "rune-infer-worker"
    }))
}

#[derive(Debug, Clone)]
pub struct Workspace {
    pub root: PathBuf,
    pub server_path: PathBuf,
    pub catalog_path: PathBuf,
}

impl Workspace {
    pub fn resolve_master(explicit_config: Option<&str>) -> std::io::Result<Self> {
        if explicit_config.is_some() {
            return Self::resolve(explicit_config);
        }
        let root = std::env::var_os("RUNE_MASTER_HOME")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .map_or_else(
                || user_home().map(|home| home.join(".rune/infer/master")),
                Ok,
            )?;
        let root = absolutize(&std::env::current_dir()?, &root);
        Ok(Self {
            server_path: root.join(DEFAULT_SERVER_REL),
            catalog_path: root.join(DEFAULT_CATALOG_REL),
            root,
        })
    }

    pub fn initialize_config(&self, server: crate::config::ServerConfig) -> anyhow::Result<()> {
        use std::io::Write;

        if self.config_exists() {
            return Ok(());
        }
        anyhow::ensure!(
            std::fs::symlink_metadata(&self.server_path).is_err()
                && std::fs::symlink_metadata(&self.catalog_path).is_err(),
            "Both configuration files are required. Preserve and complete the existing configuration."
        );
        if let Some(directory) = self.server_path.parent() {
            std::fs::create_dir_all(directory)?;
        }
        let config = crate::schema::ServerFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            server,
            bundled_defaults: None,
        };
        let bytes = serde_json::to_vec_pretty(&config)?;
        let catalog_bytes = serde_json::to_vec_pretty(&crate::schema::CatalogFile {
            schema_version: crate::schema::SCHEMA_VERSION,
            models: Vec::new(),
            roles: Default::default(),
            aliases: Default::default(),
        })?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut server_file = options.open(&self.server_path)?;
        let written = server_file.write_all(&bytes);
        drop(server_file);
        let result = written.and_then(|()| {
            let mut catalog = options.open(&self.catalog_path)?;
            let result = catalog.write_all(&catalog_bytes);
            drop(catalog);
            if result.is_err() {
                let _ = std::fs::remove_file(&self.catalog_path);
            }
            result
        });
        if result.is_err() {
            let _ = std::fs::remove_file(&self.server_path);
        }
        result?;
        Ok(())
    }
    pub fn resolve(explicit_config: Option<&str>) -> std::io::Result<Self> {
        let cwd = std::env::current_dir()?;
        let custom = std::env::var_os(HOME_ENV)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        Self::resolve_at(
            explicit_config,
            &cwd,
            custom.as_deref(),
            user_home().ok().as_deref(),
        )
    }

    fn resolve_at(
        explicit_config: Option<&str>,
        cwd: &Path,
        custom: Option<&Path>,
        user: Option<&Path>,
    ) -> std::io::Result<Self> {
        if let Some(raw) = explicit_config {
            let path = absolutize(cwd, Path::new(raw));
            if path.is_dir() {
                let root = if path.file_name().is_some_and(|n| n == "config") {
                    path.parent().unwrap_or(&path).to_path_buf()
                } else {
                    path.clone()
                };
                let cfg_dir = if path.file_name().is_some_and(|n| n == "config") {
                    path
                } else {
                    root.join("config")
                };
                return Ok(Self {
                    server_path: cfg_dir.join("server.json"),
                    catalog_path: cfg_dir.join("catalog.json"),
                    root,
                });
            }

            let parent = path.parent().unwrap_or(cwd).to_path_buf();
            let root = if parent.file_name().is_some_and(|n| n == "config") {
                parent.parent().unwrap_or(&parent).to_path_buf()
            } else {
                parent.clone()
            };

            if !path
                .file_name()
                .is_some_and(|name| name == "server.json" || name == "catalog.json")
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "Pass a configuration directory, server.json or catalog.json",
                ));
            }
            return Ok(Self {
                root,
                server_path: parent.join("server.json"),
                catalog_path: parent.join("catalog.json"),
            });
        }

        let home_forced = custom.is_some();
        let local_server = cwd.join(DEFAULT_SERVER_REL);
        let local_catalog = cwd.join(DEFAULT_CATALOG_REL);

        if !home_forced && local_server.exists() {
            return Ok(Self {
                root: cwd.to_path_buf(),
                server_path: local_server,
                catalog_path: local_catalog,
            });
        }

        let root = if let Some(custom) = custom {
            absolutize(cwd, custom)
        } else {
            let user = user.filter(|p| p.is_absolute()).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "Cannot resolve the user home; set RUNE_HOME or use --config explicitly",
                )
            })?;
            user.join(".rune").join("infer")
        };
        Ok(Self {
            server_path: root.join("config").join("server.json"),
            catalog_path: root.join("config").join("catalog.json"),
            root,
        })
    }

    pub fn enter(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.root)?;
        std::env::set_current_dir(&self.root)
    }

    pub fn env_file(&self) -> PathBuf {
        self.root.join(".env")
    }

    pub fn config_exists(&self) -> bool {
        self.server_path.exists() && self.catalog_path.exists()
    }
}

fn absolutize(cwd: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "infer home spaces {}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn fresh_default_and_overrides_do_not_need_cwd_or_user_home_fallbacks() {
        let f = Fixture::new();
        let cwd = f.0.join("unrelated");
        std::fs::create_dir(&cwd).unwrap();
        let ws = Workspace::resolve_at(None, &cwd, None, Some(&f.0)).unwrap();
        assert_eq!(ws.root, f.0.join(".rune/infer"));
        assert_eq!(ws.server_path, ws.root.join("config/server.json"));
        let plan = crate::setup::SetupPlan {
            exposure: crate::setup::Exposure::Local,
            port: 18084,
            server_api_key: None,
            cloud: vec![],
            local: vec![],
            gpu_available: false,
        };
        crate::setup::write_setup(&plan, &ws.server_path, &ws.catalog_path, &ws.env_file())
            .unwrap();
        assert!(ws.config_exists());
        assert_eq!(
            crate::config::ModelRegistry::from_files(&ws.server_path, &ws.catalog_path)
                .unwrap()
                .server
                .port,
            18084
        );
        assert!(Workspace::resolve_at(None, &cwd, None, None).is_err());
        let custom = f.0.join("custom infer");
        let ws = Workspace::resolve_at(None, &cwd, Some(&custom), None).unwrap();
        assert_eq!(ws.root, custom);
        std::fs::create_dir_all(cwd.join("config")).unwrap();
        std::fs::write(cwd.join("config/server.json"), "{}").unwrap();
        assert_eq!(
            Workspace::resolve_at(None, &cwd, None, None).unwrap().root,
            cwd
        );
        assert_eq!(
            Workspace::resolve_at(None, &cwd, Some(&custom), None)
                .unwrap()
                .root,
            custom
        );
        std::fs::create_dir_all(f.0.join("explicit/config")).unwrap();
        let path = f.0.join("explicit/config/server.json");
        assert_eq!(
            Workspace::resolve_at(Some(path.to_str().unwrap()), &cwd, Some(&custom), None)
                .unwrap()
                .root,
            f.0.join("explicit")
        );
    }
}
