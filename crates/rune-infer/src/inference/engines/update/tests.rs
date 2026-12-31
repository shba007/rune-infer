use super::*;
#[test]
fn crispasr_update_uses_reviewed_release_order() {
    let release = serde_json::json!({
        "tag_name":"v0.8.49", "rune_registry_release":2,
        "rune_registry_revisions":{"0.8.48":1,"0.8.49":2}
    });
    assert_eq!(
        checked_crispasr_registry_order(&release, "v0.8.49", Some(2), "0.8.48").unwrap(),
        std::cmp::Ordering::Less
    );
    assert_eq!(
        checked_crispasr_registry_order(&release, "v0.8.49", Some(2), "0.8.49").unwrap(),
        std::cmp::Ordering::Equal
    );
    assert!(checked_crispasr_registry_order(&release, "v0.8.49", Some(1), "0.8.48").is_err());
    assert!(checked_crispasr_registry_order(&release, "v0.8.49", Some(2), "0.8.47").is_err());
}
#[test]
fn audio_updates_require_unchanged_registry_and_known_builds() {
    let release = serde_json::json!({
        "tag_name":"v0.9.3",
        "rune_registry_release":2,
        "rune_registry_revisions":{"0.9.2":1,"0.9.3":2,"9.0.0":3}
    });
    assert!(audio_update_needed(&release, "v0.9.3", Some(2), "audio.cpp 0.9.2").unwrap());
    assert!(
        audio_update_needed(&release, "v0.9.3", Some(2), "audio.cpp 0.9.3 (rune-gguf1)").unwrap()
    );
    assert!(!audio_update_needed(&release, "v0.9.3", Some(2), "audio.cpp 0.9.3").unwrap());
    assert!(!audio_update_needed(&release, "v0.9.3", Some(2), "audio.cpp 9.0.0").unwrap());
    assert!(audio_update_needed(&release, "v0.9.3", Some(1), "audio.cpp 0.9.2").is_err());
    assert!(audio_update_needed(&release, "v0.9.3", Some(2), "audio.cpp 0.9.3 (other)").is_err());
    assert!(audio_update_needed(&release, "v0.9.3", Some(2), "audio.cpp 2.0.0").is_err());
}
#[test]
#[cfg(all(windows, target_arch = "x86_64"))]
#[ignore = "downloads the official GPU package into target, runs --version and verifies its receipt; active engines are unchanged"]
fn live_whisper_gpu_package_refresh_receipt() {
    let client = download::create_download_client().unwrap();
    let release = super::super::whisper::resolve_release(&client).unwrap();
    let asset = super::super::whisper::platform_asset(&release).unwrap();
    let package = super::super::whisper::PackageIdentity::from_asset(asset).unwrap();
    assert!(
        package.is_gpu(),
        "Requires a compatible NVIDIA driver and published GPU package"
    );
    let tag = release["tag_name"].as_str().unwrap();
    let target = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    let root = target.join(format!(
        "whisper-gpu-live-{}",
        crate::setup::generate_api_key()
    ));
    let bin = root.join("bin");
    let installed = format!("whisper.cpp version: {}", tag.trim_start_matches('v'));
    assert!(!whisper_package_is_current(
        &installed,
        tag,
        &bin.join("whisper-cpp"),
        &package
    ));
    let tx: ProgressReporter = Arc::new(|_| {});
    let stop = AtomicBool::new(false);
    stage_engine_install(
        bin.clone(),
        "whisper-cpp",
        EngineKind::WhisperCpp,
        false,
        &stop,
        &tx,
        |stage| {
            super::super::whisper::WhisperCppEngine::install_release(
                &client,
                &release,
                stage.join("whisper-cpp"),
            )
            .map_err(|e| e.to_string())
        },
        |binary| validate_install_binary(EngineKind::WhisperCpp, binary),
    )
    .unwrap();
    let current = bin.join("whisper-cpp");
    let binary = download::find_executable_recursive(&current, "whisper-cli.exe").unwrap();
    let version = candidate_version(&binary).unwrap();
    assert!(whisper_package_is_current(
        &version, tag, &current, &package
    ));
    assert!(super::super::whisper::installation_matches(
        &current, &package
    ));
    println!(
        "Verified GPU package {} · {} · staged install {}",
        package.archive,
        package.sha256,
        current.display()
    );
}

fn root() -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "rune-engine-update-{}",
        crate::setup::generate_api_key()
    ));
    std::fs::create_dir(&root).unwrap();
    root
}
#[test]
fn litert_install_requires_a_verified_dll_and_preserves_existing_runtime_files() {
    let root = root();
    let dll = root.join(super::super::litert::library_name().unwrap());
    assert!(incomplete_installation(&root, EngineKind::Litert).unwrap());
    std::fs::write(&dll, "unverified runtime").unwrap();
    assert!(
        validate_install_binary(EngineKind::Litert, &dll)
            .unwrap_err()
            .contains("checksum mismatch")
    );
    assert!(incomplete_installation(&root, EngineKind::Litert).is_err());
    assert_eq!(std::fs::read_to_string(&dll).unwrap(), "unverified runtime");
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[cfg(all(windows, target_arch = "x86_64"))]
#[ignore = "Downloads the pinned official Windows x64 LiteRT runtime into a temporary fixture"]
fn live_litert_install_is_staged_verified_and_reusable() {
    assert!(
        std::env::var_os("LITERT_LIBRARY_PATH").is_none(),
        "Run without a runtime override to check managed installation"
    );
    let root = root();
    let bin = root.join("bin");
    let tx: ProgressReporter = Arc::new(|_| {});
    let directory = super::super::litert::directory_name();
    let result = stage_engine_install(
        bin.clone(),
        &directory,
        EngineKind::Litert,
        false,
        &AtomicBool::new(false),
        &tx,
        |stage| {
            download::with_install_bin(stage, || crate::setup::install_engine(EngineKind::Litert))
        },
        |path| validate_install_binary(EngineKind::Litert, path),
    )
    .unwrap();
    assert!(result.contains("Installed litert"));
    let dll = bin.join(directory).join("libLiteRt.dll");
    assert_eq!(
        super::super::litert::runtime_version(&dll).as_deref(),
        Some(super::super::litert::version_label(true).as_str())
    );
    let reused = download::with_install_bin(bin.clone(), || {
        crate::setup::install_engine(EngineKind::Litert)
    })
    .unwrap();
    assert_eq!(reused, std::fs::canonicalize(&dll).unwrap());
    assert_eq!(
        std::fs::read_dir(&bin).unwrap().count(),
        1,
        "No staging directory left behind"
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn installation_publish_refuses_existing_empty_directory() {
    let root = root();
    let source = root.join("stage");
    let destination = root.join("existing");
    std::fs::create_dir(&source).unwrap();
    std::fs::create_dir(&destination).unwrap();
    std::fs::write(source.join("engine"), "new").unwrap();
    assert!(publish_new_engine(&source, &destination).is_err());
    assert!(source.join("engine").exists());
    assert_eq!(std::fs::read_dir(&destination).unwrap().count(), 0);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn install_failure_cleans_staging_retry_succeeds_and_existing_files_survive() {
    let root = root();
    let bin = root.join("bin");
    let stop = AtomicBool::new(false);
    let tx: ProgressReporter = Arc::new(|_| {});
    let install = |stage: PathBuf| {
        let dir = stage.join("whisper-cpp");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("whisper-cli.exe"), "fixture").unwrap();
        Ok(dir.join("whisper-cli.exe"))
    };
    let failed = stage_engine_install(
        bin.clone(),
        "whisper-cpp",
        EngineKind::WhisperCpp,
        false,
        &stop,
        &tx,
        |stage| {
            install(stage)?;
            Err("download failed".into())
        },
        |_| Ok(()),
    );
    assert!(failed.is_err());
    assert_eq!(std::fs::read_dir(&bin).unwrap().count(), 0);
    assert!(
        stage_engine_install(
            bin.clone(),
            "whisper-cpp",
            EngineKind::WhisperCpp,
            false,
            &stop,
            &tx,
            install,
            |_| Ok(())
        )
        .is_ok()
    );
    assert_eq!(
        std::fs::read_to_string(bin.join("whisper-cpp/whisper-cli.exe")).unwrap(),
        "fixture"
    );
    assert!(
        stage_engine_install(
            bin.clone(),
            "whisper-cpp",
            EngineKind::WhisperCpp,
            false,
            &stop,
            &tx,
            |_| panic!("must not overwrite"),
            |_| Ok(())
        )
        .is_err()
    );
    assert_eq!(
        std::fs::read_to_string(bin.join("whisper-cpp/whisper-cli.exe")).unwrap(),
        "fixture"
    );
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn partial_install_retries_preserve_files_and_only_publish_validated_packages() {
    let root = root();
    let bin = root.join("bin");
    let current = bin.join("whisper-cpp");
    std::fs::create_dir_all(current.join("nested")).unwrap();
    std::fs::write(current.join("nested/custom.txt"), "keep").unwrap();
    std::fs::write(current.join("old.dll"), "incomplete runtime").unwrap();
    let stop = AtomicBool::new(false);
    let tx: ProgressReporter = Arc::new(|_| {});
    let install = |stage: PathBuf| {
        let dir = stage.join("whisper-cpp");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("whisper-cli.exe");
        std::fs::write(&path, "verified fixture").unwrap();
        Ok(path)
    };
    for failure in ["download", "validation", "cancel"] {
        stop.store(false, Ordering::Relaxed);
        let result = stage_engine_install(
            bin.clone(),
            "whisper-cpp",
            EngineKind::WhisperCpp,
            false,
            &stop,
            &tx,
            |stage| {
                let path = install(stage)?;
                if failure == "download" {
                    return Err("fixture download failure".into());
                }
                Ok(path)
            },
            |_| {
                if failure == "validation" {
                    return Err("fixture validation failure".into());
                }
                if failure == "cancel" {
                    stop.store(true, Ordering::Relaxed);
                }
                Ok(())
            },
        );
        assert!(result.is_err(), "{failure}");
        assert_eq!(
            std::fs::read_to_string(current.join("nested/custom.txt")).unwrap(),
            "keep"
        );
        assert_eq!(std::fs::read_dir(&bin).unwrap().count(), 1);
    }
    stop.store(false, Ordering::Relaxed);
    let result = stage_engine_install(
        bin.clone(),
        "whisper-cpp",
        EngineKind::WhisperCpp,
        false,
        &stop,
        &tx,
        install,
        |_| Ok(()),
    )
    .unwrap();
    let backup = std::fs::read_dir(&bin)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".whisper-cpp-incomplete-")
        })
        .unwrap();
    let canonical_backup = std::fs::canonicalize(&backup).unwrap();
    assert!(result.contains(&canonical_backup.display().to_string()));
    assert_eq!(
        std::fs::read_to_string(backup.join("nested/custom.txt")).unwrap(),
        "keep"
    );
    assert_eq!(
        std::fs::read_to_string(backup.join("old.dll")).unwrap(),
        "incomplete runtime"
    );
    assert!(!current.join("old.dll").exists());
    assert!(current.join("whisper-cli.exe").exists());
    let empty = bin.join("empty");
    std::fs::create_dir(&empty).unwrap();
    assert!(incomplete_installation(&empty, EngineKind::WhisperCpp).unwrap());
    std::fs::create_dir(empty.join("nested")).unwrap();
    std::fs::write(empty.join("nested/whisper-cli"), "existing").unwrap();
    assert!(incomplete_installation(&empty, EngineKind::WhisperCpp).is_err());
    let file = bin.join("file");
    std::fs::write(&file, "keep").unwrap();
    assert!(incomplete_installation(&file, EngineKind::WhisperCpp).is_err());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn partial_install_publish_restores_original_and_never_overwrites_backup() {
    let root = root();
    let current = root.join("current");
    let source = root.join("missing-stage");
    let backup = root.join("backup");
    std::fs::create_dir(&current).unwrap();
    std::fs::write(current.join("custom.txt"), "keep").unwrap();
    assert!(
        publish_repaired_engine(&source, &current, &backup)
            .unwrap_err()
            .contains("restored")
    );
    assert!(current.join("custom.txt").exists());
    assert!(!backup.exists());
    std::fs::create_dir(&backup).unwrap();
    std::fs::write(backup.join("other.txt"), "other").unwrap();
    assert!(publish_repaired_engine(&source, &current, &backup).is_err());
    assert!(current.join("custom.txt").exists());
    assert!(backup.join("other.txt").exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn llama_update_requires_the_selected_release_and_exact_binary_build() {
    let stable = serde_json::json!({"tag_name":"v0.8.0", "rune_build_tag":"b12100"});
    assert_eq!(
        checked_llama_build(&stable, "v0.8.0", Some("b12100")).unwrap(),
        12100
    );
    for (tag, build) in [
        ("v0.7.0", Some("b12100")),
        ("v0.8.0", Some("b12101")),
        ("v0.8.0", None),
    ] {
        assert!(checked_llama_build(&stable, tag, build).is_err());
    }
    assert_eq!(
        checked_llama_build(&serde_json::json!({"tag_name":"b12100"}), "b12100", None).unwrap(),
        12100
    );
    assert!(
        checked_llama_build(&serde_json::json!({"tag_name":"v0.8.0"}), "v0.8.0", None).is_err()
    );
    for (output, build) in [
        (
            "version: 0.7.0-dev (build 11669, commit 620d2225c)",
            Some(11669),
        ),
        (
            "version: 0.8.0-dev (build 12100, commit abcdef123)",
            Some(12100),
        ),
        (
            "version: 0.8.0-dev (build 121000, commit abcdef123)",
            Some(121000),
        ),
        ("version: 0.8.0", None),
        ("build invalid", None),
    ] {
        assert_eq!(llama_binary_build(output), build);
    }
}

#[test]
fn registry_update_requires_known_order_and_unchanged_selection() {
    let release = serde_json::json!({"rune_registry_release": 2, "rune_registry_versions": {"900": 1, "3": 2, "100": 3}});
    use std::cmp::Ordering;
    assert_eq!(
        checked_registry_order(&release, Some(2), 900, 3).unwrap(),
        Ordering::Less
    );
    assert_eq!(
        checked_registry_order(&release, Some(2), 3, 3).unwrap(),
        Ordering::Equal
    );
    assert_eq!(
        checked_registry_order(&release, Some(2), 100, 3).unwrap(),
        Ordering::Greater
    );
    assert!(checked_registry_order(&release, Some(2), 999, 3).is_err());
    assert!(checked_registry_order(&release, Some(1), 900, 3).is_err());
    assert!(checked_registry_order(&release, Some(2), 900, 100).is_err());
}

#[test]
fn managed_updates_validate_preserve_extras_and_leave_original_on_failure() {
    for directory in [
        "llama-upstream",
        "llama-prism",
        "nemo-speech",
        "sd-server",
        "needle",
        super::super::basalt::NAME,
    ] {
        let executable = match directory {
            "nemo-speech" => "nemo-speech.exe",
            "sd-server" => "sd-server.exe",
            "needle" => "needle.exe",
            super::super::basalt::NAME => "basalt.exe",
            _ => "llama-server.exe",
        };
        let root = root();
        let bin = root.join("bin");
        let current = bin.join(directory);
        std::fs::create_dir_all(&current).unwrap();
        std::fs::write(current.join(executable), "old engine").unwrap();
        std::fs::write(current.join("ggml-old.dll"), "old runtime").unwrap();
        std::fs::write(current.join("custom.json"), "custom configuration").unwrap();
        let sibling = bin.join(if directory == "llama-prism" {
            "llama-upstream"
        } else {
            "llama-prism"
        });
        std::fs::create_dir(&sibling).unwrap();
        std::fs::write(sibling.join("llama-server.exe"), "untouched sibling").unwrap();
        if directory == "needle" {
            std::fs::write(current.join(".needle-install.json"), "old receipt").unwrap();
        }
        let tx: ProgressReporter = Arc::new(|_| {});
        let stop = AtomicBool::new(false);
        for failure in ["download", "validation", "external", "cancel", "none"] {
            stop.store(false, Ordering::Relaxed);
            let result = stage_engine_update(
                bin.clone(),
                directory,
                &stop,
                &tx,
                |stage| {
                    if directory == "needle" {
                        std::fs::write(stage.join(".needle-install.json"), "new receipt").unwrap();
                    }
                    let path = stage.join(executable);
                    std::fs::write(&path, "new engine").unwrap();
                    std::fs::write(stage.join("ggml-new.dll"), "new runtime").unwrap();
                    match failure {
                        "download" => Err("fixture download failure".into()),
                        "external" => Ok(current.join(executable)),
                        _ => Ok(path),
                    }
                },
                |_| {
                    if failure == "validation" {
                        return Err("wrong build".into());
                    }
                    if failure == "cancel" {
                        stop.store(true, Ordering::Relaxed);
                    }
                    Ok(())
                },
            );
            if failure != "none" {
                assert!(result.is_err(), "{failure}");
                assert_eq!(
                    std::fs::read_to_string(current.join(executable)).unwrap(),
                    "old engine"
                );
                assert_eq!(std::fs::read_dir(&bin).unwrap().count(), 2);
            } else {
                let message = result.unwrap();
                let backup = std::fs::read_dir(&bin)
                    .unwrap()
                    .map(|entry| entry.unwrap().path())
                    .find(|path| {
                        path.file_name()
                            .unwrap()
                            .to_string_lossy()
                            .starts_with(&format!(".{directory}-backup-"))
                    })
                    .unwrap();
                let canonical_backup = std::fs::canonicalize(&backup).unwrap();
                assert!(message.contains(&canonical_backup.display().to_string()));
                assert_eq!(
                    std::fs::read_to_string(current.join(executable)).unwrap(),
                    "new engine"
                );
                assert_eq!(
                    std::fs::read_to_string(current.join("custom.json")).unwrap(),
                    "custom configuration"
                );
                assert!(current.join("ggml-new.dll").exists());
                assert!(!current.join("ggml-old.dll").exists());
                assert!(backup.join(executable).exists());
                if directory == "needle" {
                    assert_eq!(
                        std::fs::read_to_string(current.join(".needle-install.json")).unwrap(),
                        "new receipt"
                    );
                    assert_eq!(
                        std::fs::read_to_string(backup.join(".needle-install.json")).unwrap(),
                        "old receipt"
                    );
                }
                assert!(backup.join("ggml-old.dll").exists());
            }
        }
        assert_eq!(
            std::fs::read_to_string(sibling.join("llama-server.exe")).unwrap(),
            "untouched sibling"
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn prism_updates_require_matching_release_build_and_commit() {
    let tag = "prism-b12128-d7b2896";
    let release = serde_json::json!({"tag_name":tag});
    let (build, commit) = checked_prism_build(&release, tag, None).unwrap();
    assert_eq!(build, 12128);
    assert_eq!(commit, "d7b2896");
    assert!(checked_prism_build(&release, "prism-b12129-d7b2896", None).is_err());
    assert!(checked_prism_build(&release, tag, Some("b12128")).is_err());
    for invalid in [
        "b12128",
        "prism-b12128",
        "prism-b12128-bad",
        "prism-b1-zzzzzzz",
        "prism-b-abcdef1",
        "prism-b1-abcdef1/extra",
        "prism-b18446744073709551616-abcdef1",
    ] {
        assert!(
            checked_prism_build(&serde_json::json!({"tag_name":invalid}), invalid, None).is_err(),
            "{invalid}"
        );
    }
    for (output, matches) in [
        ("0.2.0-dev (build 12128, commit d7b2896aa)", true),
        ("0.2.0-dev (build 12128, commit D7B2896)", true),
        ("0.2.0-dev (build 12129, commit d7b2896)", false),
        ("0.2.0-dev (build 12128, commit c9c34bc9c)", false),
        ("0.2.0-dev (build 12128)", false),
        ("0.2.0-dev (build 12128, commit d7b)", false),
    ] {
        assert_eq!(
            llama_version_matches(output, build, Some(&commit)),
            matches,
            "{output}"
        );
    }
}

#[test]
fn nemo_updates_check_release_identity_and_exact_engine_version() {
    let release = serde_json::json!({"tag_name":"v0.3.0"});
    assert_eq!(checked_nemo_release(&release, "v0.3.0").unwrap(), (0, 3, 0));
    assert!(checked_nemo_release(&release, "v0.4.0").is_err());
    for invalid in [
        "",
        "nightly",
        "v0.3",
        "v0.3.0-dev",
        "v0.3.0.1",
        "release v0.3.0",
    ] {
        assert!(checked_nemo_release(&serde_json::json!({"tag_name":invalid}), invalid).is_err());
    }
    for (output, expected) in [
        ("nemo-speech 0.3.0\n", Some((0, 3, 0))),
        ("nemo-speech 0.2.0", Some((0, 2, 0))),
        ("nemo-speech 0.3.1", Some((0, 3, 1))),
        ("nemo-speech 0.3.00", Some((0, 3, 0))),
        ("other-engine 0.3.0", None),
        ("nemo-speech 0.3.0-dev", None),
        ("nemo-speech 0.3.0.1", None),
        ("nemo-speech unrelated 0.3.0", None),
    ] {
        assert_eq!(nemo_binary_version(output), expected, "{output}");
    }
}

#[test]
fn nemo_updates_use_registry_order_and_reject_unknown_or_changed_releases() {
    let release = serde_json::json!({"rune_registry_release":2,"rune_registry_revisions":{"9.0.0":1,"1.0.0":2,"3.0.0":3}});
    use std::cmp::Ordering;
    assert_eq!(
        checked_nemo_registry_order(&release, Some(2), (9, 0, 0), "v1.0.0").unwrap(),
        Ordering::Less
    );
    assert_eq!(
        checked_nemo_registry_order(&release, Some(2), (1, 0, 0), "v1.0.0").unwrap(),
        Ordering::Equal
    );
    assert_eq!(
        checked_nemo_registry_order(&release, Some(2), (3, 0, 0), "v1.0.0").unwrap(),
        Ordering::Greater
    );
    assert!(checked_nemo_registry_order(&release, Some(2), (4, 0, 0), "v1.0.0").is_err());
    assert!(checked_nemo_registry_order(&release, Some(1), (9, 0, 0), "v1.0.0").is_err());
}

#[test]
fn sd_updates_require_verified_forward_ancestry() {
    let base = "a".repeat(40);
    let fixture = serde_json::json!({
        "base_commit":{"sha":base}, "merge_base_commit":{"sha":base},
        "status":"ahead", "ahead_by":2, "behind_by":0,
    });
    for (status, ahead, behind, expected) in [
        ("ahead", 2, 0, Some(true)),
        ("identical", 0, 0, Some(false)),
        ("behind", 0, 2, None),
        ("diverged", 2, 1, None),
        ("ahead", 2, 1, None),
        ("ahead", 0, 0, None),
        ("identical", 1, 0, None),
        ("unknown", 2, 0, None),
    ] {
        let mut value = fixture.clone();
        value["status"] = serde_json::json!(status);
        value["ahead_by"] = serde_json::json!(ahead);
        value["behind_by"] = serde_json::json!(behind);
        assert_eq!(
            sd_update_is_forward("aaaaaaa", &value).ok(),
            expected,
            "{status}/{ahead}/{behind}"
        );
    }
    for (field, value) in [
        ("base_commit", serde_json::json!({"sha":"b".repeat(40)})),
        (
            "merge_base_commit",
            serde_json::json!({"sha":"b".repeat(40)}),
        ),
        ("base_commit", serde_json::json!({"sha":"aaaaaaa"})),
        ("ahead_by", serde_json::Value::Null),
        ("behind_by", serde_json::Value::Null),
    ] {
        let mut response = fixture.clone();
        response[field] = value;
        assert!(
            sd_update_is_forward("aaaaaaa", &response).is_err(),
            "{field}"
        );
    }
    assert!(sd_update_is_forward("", &fixture).is_err());
    assert!(sd_update_is_forward("aaaaaaa", &serde_json::json!({})).is_err());
}

#[test]
fn installed_version_matches_exact_release_without_network() {
    assert!(version_matches("audio.cpp 0.9.3\ngit: abc", "v0.9.3"));
    assert!(!version_matches("audio.cpp 0.9.30", "v0.9.3"));
    assert!(!version_matches("audio.cpp 0.9.2", "v0.9.3"));
    assert!(!version_matches("", ""));
}

#[test]
fn backup_cleanup_removes_old_engine_files_and_preserves_changed_extras() {
    let root = root();
    let current = root.join("audiocpp");
    let backup = root.join(".audio-backup-fixture");
    std::fs::create_dir(&current).unwrap();
    std::fs::create_dir(&backup).unwrap();
    std::fs::write(current.join("audiocpp_cli.exe"), "new").unwrap();
    std::fs::write(current.join("config.json"), "new config").unwrap();
    std::fs::write(current.join("same.txt"), "same").unwrap();
    std::fs::write(backup.join("audiocpp_cli.exe"), "old").unwrap();
    std::fs::write(backup.join("ggml-cuda.dll"), "old library").unwrap();
    std::fs::write(backup.join("config.json"), "custom old config").unwrap();
    std::fs::write(backup.join("ggml-user.dll"), "custom library").unwrap();
    std::fs::write(backup.join("same.txt"), "same").unwrap();
    assert!(!cleanup_backup_for(&backup, &current, BackupKind::Audio).unwrap());
    assert!(!backup.join("audiocpp_cli.exe").exists());
    assert!(!backup.join("ggml-cuda.dll").exists());
    assert!(!backup.join("same.txt").exists());
    assert_eq!(
        std::fs::read_to_string(backup.join("config.json")).unwrap(),
        "custom old config"
    );
    assert_eq!(
        std::fs::read_to_string(current.join("audiocpp_cli.exe")).unwrap(),
        "new"
    );
    assert!(backup.join("ggml-user.dll").exists());
    std::fs::remove_file(backup.join("config.json")).unwrap();
    std::fs::remove_file(backup.join("ggml-user.dll")).unwrap();
    assert!(cleanup_backup_for(&backup, &current, BackupKind::Audio).unwrap());
    assert!(!backup.exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn whisper_update_removes_old_engine_and_retains_custom_files_and_backup_on_conflict() {
    let root = root();
    let current = root.join("whisper-cpp");
    let stage = root.join("stage");
    let backup = root.join(".whisper-backup-fixture");
    std::fs::create_dir(&current).unwrap();
    std::fs::create_dir(&stage).unwrap();
    std::fs::write(current.join("whisper-cli.exe"), "old").unwrap();
    std::fs::write(current.join("whisper.dll"), "old library").unwrap();
    std::fs::write(current.join("user.txt"), "custom").unwrap();
    std::fs::write(current.join("custom.dll"), "custom library").unwrap();
    std::fs::write(
        current.join(super::super::whisper::INSTALL_RECEIPT),
        "old package receipt",
    )
    .unwrap();
    std::fs::write(stage.join("whisper-cli.exe"), "new").unwrap();
    std::fs::write(stage.join("whisper.dll"), "new library").unwrap();
    std::fs::write(
        stage.join(super::super::whisper::INSTALL_RECEIPT),
        "new package receipt",
    )
    .unwrap();
    preserve_extras(&current, &stage).unwrap();
    publish(&current, &stage, &backup).unwrap();
    assert!(!cleanup_backup_for(&backup, &current, BackupKind::Whisper).unwrap());
    assert_eq!(
        std::fs::read_to_string(current.join("whisper-cli.exe")).unwrap(),
        "new"
    );
    assert_eq!(
        std::fs::read_to_string(current.join("user.txt")).unwrap(),
        "custom"
    );
    assert!(!backup.join("whisper-cli.exe").exists());
    assert!(!backup.join("whisper.dll").exists());
    assert!(!backup.join(super::super::whisper::INSTALL_RECEIPT).exists());
    assert_eq!(
        std::fs::read_to_string(current.join(super::super::whisper::INSTALL_RECEIPT)).unwrap(),
        "new package receipt"
    );
    assert!(backup.join("custom.dll").exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn version_matching_is_exact_for_whisper() {
    assert!(version_matches("whisper.cpp version: 1.9.2", "v1.9.2"));
    assert!(!version_matches("whisper.cpp version: 1.9.20", "v1.9.2"));
    assert!(!version_matches("whisper.cpp version: 1.9.2-dev", "v1.9.2"));
    assert!(semantic_version("whisper.cpp version: 1.9.3") > semantic_version("v1.9.2"));
    assert_eq!(semantic_version("whisper.cpp version: 1.9.2-dev"), None);
}

#[test]
fn crispasr_selects_only_matching_known_backends() {
    let cuda =
        "version : 0.8.43\nggml backends : cpu,cuda\ncuda toolkit : 13.0.48 (build/link target)\n";
    assert_eq!(crispasr_version(cuda), Some("0.8.43"));
    assert_eq!(
        crispasr_asset_name(cuda).unwrap(),
        "crispasr-windows-x86_64-cuda13.zip"
    );
    assert_eq!(
        crispasr_asset_name("ggml backends : cpu,vulkan").unwrap(),
        "crispasr-windows-x86_64-vulkan.zip"
    );
    assert!(crispasr_asset_name("ggml backends : cpu,cuda\ncuda toolkit: unknown").is_err());
    assert!(crispasr_asset_name("version : 0.8.43").is_err());
    assert!(crispasr_version("version : malformed").is_none());
    assert_eq!(
        crispasr_hardware_asset_for(Some((13, 0)), Some((8, 9)), true),
        "crispasr-windows-x86_64-cuda13.zip"
    );
    assert_eq!(
        crispasr_hardware_asset_for(Some((13, 0)), Some((6, 1)), true),
        "crispasr-windows-x86_64-cuda126.zip"
    );
    assert_eq!(
        crispasr_hardware_asset_for(Some((12, 8)), Some((8, 0)), true),
        "crispasr-windows-x86_64-cuda.zip"
    );
    assert_eq!(
        crispasr_hardware_asset_for(None, None, false),
        "crispasr-windows-x86_64-cpu-legacy.zip"
    );
}

#[test]
fn crispasr_replacement_preserves_custom_files_and_cleans_known_runtime() {
    let root = root();
    let current = root.join("crispasr");
    let stage = root.join("stage");
    let backup = root.join(".crispasr-backup-fixture");
    std::fs::create_dir(&current).unwrap();
    std::fs::create_dir(&stage).unwrap();
    std::fs::write(current.join("crispasr.exe"), "old").unwrap();
    std::fs::write(current.join("crispasr.dll"), "old library").unwrap();
    std::fs::write(current.join("config.json"), "user config").unwrap();
    std::fs::write(current.join("custom.dll"), "user library").unwrap();
    std::fs::write(stage.join("crispasr.exe"), "new").unwrap();
    std::fs::write(stage.join("crispasr.dll"), "new library").unwrap();
    preserve_extras(&current, &stage).unwrap();
    publish(&current, &stage, &backup).unwrap();
    assert!(!cleanup_backup_for(&backup, &current, BackupKind::Crispasr).unwrap());
    assert_eq!(
        std::fs::read_to_string(current.join("config.json")).unwrap(),
        "user config"
    );
    assert_eq!(
        std::fs::read_to_string(current.join("crispasr.exe")).unwrap(),
        "new"
    );
    assert!(!backup.join("crispasr.exe").exists());
    assert!(!backup.join("crispasr.dll").exists());
    assert!(backup.join("custom.dll").exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn publishing_preserves_backup_and_restores_after_failure() {
    let root = root();
    let old = root.join("old");
    let staged = root.join("stage");
    let backup = root.join("backup");
    std::fs::create_dir(&old).unwrap();
    std::fs::write(old.join("engine"), "old").unwrap();
    assert!(publish(&old, &staged, &backup).is_err());
    assert_eq!(std::fs::read_to_string(old.join("engine")).unwrap(), "old");
    std::fs::create_dir(&staged).unwrap();
    std::fs::write(staged.join("engine"), "new").unwrap();
    std::fs::write(old.join("custom"), "keep").unwrap();
    std::fs::write(old.join("old-runtime.dll"), "old library").unwrap();
    preserve_extras(&old, &staged).unwrap();
    publish(&old, &staged, &backup).unwrap();
    assert_eq!(std::fs::read_to_string(old.join("engine")).unwrap(), "new");
    assert_eq!(std::fs::read_to_string(old.join("custom")).unwrap(), "keep");
    assert_eq!(
        std::fs::read_to_string(backup.join("engine")).unwrap(),
        "old"
    );
    assert!(!old.join("old-runtime.dll").exists());
    assert!(backup.join("old-runtime.dll").exists());
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn removing_a_managed_bundle_preserves_its_neighbors() {
    let bin = std::env::temp_dir().join(format!(
        "rune-engine-removal-{}",
        crate::setup::generate_api_key()
    ));
    let bundle = bin.join("reviewed");
    let binary = bundle.join("nested/engine");
    let standalone = bin.join("standalone");
    std::fs::create_dir_all(binary.parent().unwrap()).unwrap();
    std::fs::write(&binary, b"bundle").unwrap();
    std::fs::write(&standalone, b"keep").unwrap();
    assert!(remove_managed_bundle(&bin, &standalone).is_err());
    remove_managed_bundle(&bin, &binary).unwrap();
    assert!(!bundle.exists());
    assert_eq!(std::fs::read(&standalone).unwrap(), b"keep");
    std::fs::remove_file(standalone).unwrap();
    std::fs::remove_dir(bin).unwrap();
}

#[test]
fn cancelled_or_rejected_archive_keeps_installed_engine_and_removes_stage() {
    let bin = std::env::temp_dir().join(crate::setup::generate_api_key());
    let current = bin.join("audio");
    std::fs::create_dir_all(&current).unwrap();
    std::fs::write(current.join("engine"), b"installed").unwrap();
    let events: ProgressReporter = Arc::new(|_| panic!("unexpected publication"));
    for cancel in [false, true] {
        let stop = AtomicBool::new(false);
        let result = staging::update_archive(
            &bin,
            &current,
            BackupKind::Audio,
            &stop,
            &events,
            "test",
            |stage| {
                std::fs::write(stage.join("engine"), b"candidate").unwrap();
                if !cancel {
                    return Err("Invalid candidate".into());
                }
                stop.store(true, Ordering::Relaxed);
                Ok(())
            },
        );
        assert_eq!(
            result.unwrap_err(),
            if cancel {
                "Update cancelled"
            } else {
                "Invalid candidate"
            }
        );
        assert_eq!(std::fs::read(current.join("engine")).unwrap(), b"installed");
        assert_eq!(std::fs::read_dir(&bin).unwrap().count(), 1);
    }
    std::fs::remove_dir_all(bin).unwrap();
}

#[test]
fn updating_an_engine_swaps_it_and_keeps_extra_files() {
    let root = root();
    let bin = root.join("bin");
    let name = format!("speech{}", std::env::consts::EXE_SUFFIX);
    let current = bin.join("speech-cpp");
    std::fs::create_dir_all(&current).unwrap();
    std::fs::write(current.join(&name), "old").unwrap();
    std::fs::write(current.join("libold.so.1"), "old library").unwrap();
    std::fs::write(current.join("notes.txt"), "kept").unwrap();
    let events: ProgressReporter = Arc::new(|_| {});
    let update = |valid: bool| {
        stage_engine_install(
            bin.clone(),
            "speech-cpp",
            EngineKind::SpeechCpp,
            true,
            &AtomicBool::new(false),
            &events,
            |stage| {
                let folder = stage.join("speech-cpp");
                std::fs::create_dir_all(&folder).unwrap();
                std::fs::write(folder.join(&name), "new").unwrap();
                Ok(folder.join(&name))
            },
            |_| valid.then_some(()).ok_or("wrong release".into()),
        )
    };
    assert_eq!(update(false).unwrap_err(), "wrong release");
    let read = |file: &str| std::fs::read_to_string(current.join(file));
    assert_eq!(read(&name).unwrap(), "old");
    update(true).unwrap();
    assert_eq!(read(&name).unwrap(), "new");
    assert_eq!(read("notes.txt").unwrap(), "kept");
    assert!(read("libold.so.1").is_err());
    // Neither the staging folder nor the old engine stays behind.
    assert_eq!(std::fs::read_dir(&bin).unwrap().count(), 1);
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
#[cfg(unix)]
fn only_links_inside_the_engine_are_accepted() {
    use std::os::unix::fs::symlink;
    let root = root();
    std::fs::write(root.join("libx.so.1.2"), "library").unwrap();
    symlink("libx.so.1.2", root.join("libx.so.1")).unwrap();
    std::fs::create_dir(root.join("bin")).unwrap();
    std::fs::write(root.join("bin/libz.so"), "library").unwrap();
    symlink("bin/libz.so", root.join("libz.so")).unwrap();
    ensure_no_links(&root).unwrap();
    symlink("../../outside.so", root.join("bin/outside.so")).unwrap();
    assert!(ensure_no_links(&root).is_err());
    std::fs::remove_file(root.join("bin/outside.so")).unwrap();
    symlink("/etc/hostname", root.join("liby.so.1")).unwrap();
    assert!(ensure_no_links(&root).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
#[cfg(windows)]
#[test]
fn engine_folder_move_waits_for_an_open_file() {
    let root = std::env::temp_dir().join(crate::setup::generate_api_key());
    let source = root.join("staged");
    std::fs::create_dir_all(&source).unwrap();
    std::fs::write(source.join("engine.exe"), b"new").unwrap();
    let held = std::fs::File::open(source.join("engine.exe")).unwrap();
    let destination = root.join("installed");
    assert!(crate::model_registry::rename_no_replace(&source, &destination).is_err());
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(1));
        drop(held);
    });
    publish_new_engine(&source, &destination).unwrap();
    release.join().unwrap();
    assert!(destination.join("engine.exe").is_file());
    std::fs::remove_dir_all(root).unwrap();
}
