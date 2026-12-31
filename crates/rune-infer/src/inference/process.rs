use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};

#[doc(hidden)]
pub fn system_command(name: &str) -> Command {
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| "C:/Windows".into());
        let relative = match name {
            "tar" => "System32/tar.exe",
            "taskkill" => "System32/taskkill.exe",
            "powershell" => "System32/WindowsPowerShell/v1.0/powershell.exe",
            _ => unreachable!("only fixed system utilities are resolved here"),
        };
        quiet(root.join(relative))
    }
    #[cfg(not(windows))]
    {
        Command::new(name)
    }
}

pub(crate) fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut command = Command::new(program);
    no_window(&mut command);
    command
}

/// Keeps a child from opening a console window when the desktop app, which has none, starts it.
pub(crate) fn no_window(command: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = command;
}

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;

#[cfg(windows)]
#[derive(Clone, Copy)]
struct JobHandle(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
unsafe impl Send for JobHandle {}
#[cfg(windows)]
unsafe impl Sync for JobHandle {}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(
        lpjobattributes: *const std::ffi::c_void,
        lpname: *const u16,
    ) -> windows_sys::Win32::Foundation::HANDLE;
}

#[cfg(windows)]
static GLOBAL_JOB_OBJECT: std::sync::OnceLock<Option<JobHandle>> = std::sync::OnceLock::new();

#[cfg(windows)]
fn get_job_object() -> Option<windows_sys::Win32::Foundation::HANDLE> {
    GLOBAL_JOB_OBJECT
        .get_or_init(|| unsafe {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::JobObjects::{
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JobObjectExtendedLimitInformation, SetInformationJobObject,
            };

            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                tracing::warn!("[Supervisor] Failed to create JobObject");
                return None;
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let res = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const std::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );

            if res == 0 {
                tracing::warn!("[Supervisor] Failed to set JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE");
                CloseHandle(job);
                return None;
            }

            Some(JobHandle(job))
        })
        .map(|h| h.0)
}

static PID_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Linux ties PR_SET_PDEATHSIG to the spawning thread. Tokio retires idle
/// blocking threads while their models are still resident. Give persistent
/// engines one launcher that lives as long as the worker process.
pub(crate) fn spawn_resident(mut command: Command) -> std::io::Result<Child> {
    configure_death_signal(&mut command);
    #[cfg(not(target_os = "linux"))]
    {
        command.spawn()
    }
    #[cfg(target_os = "linux")]
    {
        use std::sync::{LazyLock, mpsc};
        type Request = (Command, mpsc::Sender<std::io::Result<Child>>);
        static LAUNCHER: LazyLock<std::io::Result<mpsc::Sender<Request>>> = LazyLock::new(|| {
            let (tx, rx) = mpsc::channel::<Request>();
            std::thread::Builder::new()
                .name("engine-launcher".into())
                .spawn(move || {
                    for (mut cmd, reply) in rx {
                        if let Err(mpsc::SendError(Ok(mut child))) = reply.send(cmd.spawn()) {
                            let _ = child.kill();
                            let _ = child.wait();
                        }
                    }
                })?;
            Ok(tx)
        });
        let (reply, rx) = mpsc::channel();
        let stopped = || std::io::Error::other("Engine launcher stopped");
        LAUNCHER
            .as_ref()
            .map_err(|e| std::io::Error::new(e.kind(), e.to_string()))?
            .send((command, reply))
            .map_err(|_| stopped())?;
        rx.recv().map_err(|_| stopped())?
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn resident_survives_loader_thread_exit() {
    use std::io::{BufRead, BufReader};
    let mut child = std::thread::spawn(|| {
        let mut cmd = Command::new("/bin/cat");
        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped());
        spawn_resident(cmd).unwrap()
    })
    .join()
    .unwrap();
    writeln!(child.stdin.take().unwrap(), "alive").unwrap();
    let line = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .next()
        .unwrap()
        .unwrap();
    assert_eq!(line, "alive");
    assert!(child.wait().unwrap().success());
}

pub fn configure_death_signal(_cmd: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            _cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    {
        use std::os::unix::process::CommandExt;
        unsafe {
            _cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }
    }
}

pub fn attach_to_supervisor(child: &Child) {
    let _ = try_attach_to_supervisor(child);
}

fn try_attach_to_supervisor(child: &Child) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        if let Some(job) = get_job_object() {
            unsafe {
                use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
                let handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
                if AssignProcessToJobObject(job, handle) == 0 && crate::embedding::root().is_some()
                {
                    return Err(std::io::Error::last_os_error());
                }
            }
        } else if crate::embedding::root().is_some() {
            return Err(std::io::Error::other(
                "Cannot create Infer engine job object",
            ));
        }
    }
    register_pid(child.id());
    Ok(())
}

const ENGINE_LIST: &str = "logs/.active_pids";

/// A process number is given out again once its process ends, so a process is only
/// recognised together with its start time, in whatever unit the system counts.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Process {
    pid: u32,
    started: u64,
}

impl Process {
    fn running(pid: u32) -> Option<Self> {
        started(pid).map(|started| Self { pid, started })
    }

    fn is_running(self) -> bool {
        started(self.pid) == Some(self.started)
    }
}

/// When a running process started. `None` if it has ended or cannot be read.
#[cfg(target_os = "linux")]
fn started(pid: u32) -> Option<u64> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The name comes second, in brackets, and may itself hold spaces and brackets.
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
    let state = fields.next()?;
    if matches!(state, "Z" | "X") {
        return None;
    }
    fields.nth(18)?.parse().ok()
}

#[cfg(target_os = "macos")]
fn started(pid: u32) -> Option<u64> {
    let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
    let read = unsafe {
        libc::proc_pidinfo(
            libc::c_int::try_from(pid).ok()?,
            libc::PROC_PIDTBSDINFO,
            0,
            (&raw mut info).cast(),
            size,
        )
    };
    (read == size && info.pbi_status != libc::SZOMB)
        .then(|| info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec)
}

#[cfg(windows)]
fn started(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut ended, mut kernel, mut user) = (zero, zero, zero, zero);
    let mut code = 0;
    let read = unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return None;
        }
        let read = GetExitCodeProcess(handle, &mut code) != 0
            && GetProcessTimes(handle, &mut created, &mut ended, &mut kernel, &mut user) != 0;
        CloseHandle(handle);
        read
    };
    (read && code == STILL_ACTIVE as u32)
        .then(|| (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn started(_: u32) -> Option<u64> {
    None
}

/// An engine and the worker that started it, kept on disk in case that worker crashes.
/// Several workers can share the list.
#[derive(Clone, Copy)]
struct Record {
    owner: Process,
    engine: Process,
}

impl Record {
    /// `None` for the bare process numbers of older versions, which prove nothing.
    fn parse(line: &str) -> Option<Self> {
        let fields: Vec<u64> = line
            .split_whitespace()
            .map(|field| field.parse().ok())
            .collect::<Option<_>>()?;
        let &[owner, owner_started, engine, engine_started] = fields.as_slice() else {
            return None;
        };
        let process = |pid, started| {
            Some(Process {
                pid: u32::try_from(pid).ok()?,
                started,
            })
        };
        Some(Self {
            owner: process(owner, owner_started)?,
            engine: process(engine, engine_started)?,
        })
    }

    fn line(self) -> String {
        let Self { owner, engine } = self;
        format!(
            "{} {} {} {}\n",
            owner.pid, owner.started, engine.pid, engine.started
        )
    }
}

fn rewrite(list: &Path, mut keep: impl FnMut(Record) -> bool) {
    let Ok(content) = fs::read_to_string(list) else {
        return;
    };
    let kept: String = content
        .lines()
        .filter_map(Record::parse)
        .filter(|record| keep(*record))
        .map(Record::line)
        .collect();
    let _ = fs::write(list, kept);
}

pub fn register_pid(pid: u32) {
    if crate::embedding::root().is_some() {
        return;
    }
    let _lock = PID_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (Some(owner), Some(engine)) = (Process::running(std::process::id()), Process::running(pid))
    else {
        return;
    };
    let _ = fs::create_dir_all("logs");
    if let Ok(mut file) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(ENGINE_LIST)
    {
        let _ = file.write_all(Record { owner, engine }.line().as_bytes());
    }
}

pub fn unregister_pid(pid: u32) {
    if crate::embedding::root().is_some() {
        return;
    }
    let _lock = PID_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    rewrite(Path::new(ENGINE_LIST), |record| {
        record.owner.pid != std::process::id() || record.engine.pid != pid
    });
}

/// Stops the engines that a crashed worker left behind, and at shutdown this worker's own.
/// Another running worker keeps its engines.
pub fn cleanup_orphaned_pids() {
    if crate::embedding::root().is_some() {
        return;
    }
    let _lock = PID_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    stop_leftovers(Path::new(ENGINE_LIST));
}

fn stop_leftovers(list: &Path) {
    rewrite(list, |Record { owner, engine }| {
        if owner.pid != std::process::id() && owner.is_running() {
            return true;
        }
        if engine.is_running() {
            tracing::warn!(
                "[Supervisor] Stopping an engine left behind by worker {} (PID: {})",
                owner.pid,
                engine.pid
            );
            kill_pid(engine.pid);
        }
        false
    });
}

pub fn kill_pid(pid: u32) {
    #[cfg(windows)]
    {
        let _ = crate::inference::process::system_command("taskkill")
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .output();
    }
    #[cfg(unix)]
    {
        unsafe {
            let pid_t = pid as libc::pid_t;
            if pid_t > 1 {
                let _ = libc::kill(-pid_t, libc::SIGKILL);
                let _ = libc::kill(pid_t, libc::SIGKILL);
            }
        }
    }
}

pub struct ProcessGuard {
    child: Child,
    label: String,
}

impl ProcessGuard {
    pub fn new(child: Child, label: impl Into<String>) -> Arc<Mutex<Self>> {
        Self::try_new(child, label).expect("Cannot supervise engine process")
    }

    pub fn try_new(
        mut child: Child,
        label: impl Into<String>,
    ) -> std::io::Result<Arc<Mutex<Self>>> {
        let label = label.into();
        if let Err(error) = try_attach_to_supervisor(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        tracing::info!(
            "[Supervisor] Registered managed process '{}' (PID: {})",
            label,
            child.id()
        );
        Ok(Arc::new(Mutex::new(Self { child, label })))
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }

    pub fn terminate(&mut self) -> std::io::Result<()> {
        self.child.kill()
    }

    pub fn replace_child(&mut self, new_child: Child) -> std::io::Result<()> {
        let old_pid = self.child.id();
        let _ = self.child.kill();
        let _ = self.child.wait();
        unregister_pid(old_pid);
        try_attach_to_supervisor(&new_child)?;
        tracing::info!(
            "[Supervisor] Replaced managed process '{}' (new PID: {})",
            self.label,
            new_child.id()
        );
        self.child = new_child;
        Ok(())
    }
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        let pid = self.child.id();
        tracing::warn!(
            "[Supervisor] Shutting down {} (PID: {})...",
            self.label,
            pid
        );
        let _ = self.child.kill();
        let _ = self.child.wait();
        unregister_pid(pid);
        tracing::info!(
            "[Supervisor] Process {} (PID: {}) terminated and VRAM released.",
            self.label,
            pid
        );
    }
}

pub struct SafeBlockingClient(Option<reqwest::blocking::Client>);

impl SafeBlockingClient {
    pub fn new(client: reqwest::blocking::Client) -> Self {
        Self(Some(client))
    }
}

impl std::ops::Deref for SafeBlockingClient {
    type Target = reqwest::blocking::Client;

    fn deref(&self) -> &Self::Target {
        self.0.as_ref().expect("SafeBlockingClient alive")
    }
}

impl Drop for SafeBlockingClient {
    fn drop(&mut self) {
        if let Some(client) = self.0.take() {
            if tokio::runtime::Handle::try_current().is_ok() {
                let _ = std::thread::Builder::new()
                    .name("safe-client-drop".into())
                    .spawn(move || drop(client));
            } else {
                drop(client);
            }
        }
    }
}

pub fn http_probe_success(port: u16, path: &str) -> bool {
    let Ok(addr) = format!("127.0.0.1:{port}").parse::<std::net::SocketAddr>() else {
        return false;
    };
    let Ok(mut stream) =
        std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(300))
    else {
        return false;
    };
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_millis(300)));
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(500)));

    use std::io::{Read, Write};
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let _ = stream.flush();

    let mut buf = [0u8; 64];
    let Ok(()) = stream.read_exact(&mut buf[..12]) else {
        return false;
    };
    let response_header = String::from_utf8_lossy(&buf[..12]);
    if let Some(status_part) = response_header.split_whitespace().nth(1) {
        status_part.starts_with('2')
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A real process that runs for a minute, stopped when the test ends.
    struct Sleeper(Child);
    impl Sleeper {
        fn new() -> Self {
            #[cfg(windows)]
            let mut command = {
                let mut command = system_command("powershell");
                command.args(["-NoProfile", "-Command", "Start-Sleep -Seconds 60"]);
                command
            };
            #[cfg(not(windows))]
            let mut command = {
                let mut command = Command::new("sleep");
                command.arg("60");
                configure_death_signal(&mut command);
                command
            };
            command
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            Self(crate::embedding::no_window(&mut command).spawn().unwrap())
        }
        fn process(&self) -> Process {
            Process::running(self.0.id()).expect("the process has just started")
        }
        fn stopped(&mut self) -> bool {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while std::time::Instant::now() < deadline {
                if self.0.try_wait().unwrap().is_some() {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            false
        }
        fn untouched(&mut self) -> bool {
            self.0.try_wait().unwrap().is_none()
        }
    }
    impl Drop for Sleeper {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn only_engines_without_a_worker_are_stopped() {
        let mut crashed_worker = Sleeper::new();
        let crashed = crashed_worker.process();
        assert!(crashed.is_running());
        crashed_worker.0.kill().unwrap();
        crashed_worker.0.wait().unwrap();
        assert!(!crashed.is_running());

        let running_worker = Sleeper::new();
        let mut left_behind = Sleeper::new();
        let mut in_use = Sleeper::new();
        let mut reused = Sleeper::new();
        let mut old_format = Sleeper::new();
        let mut own = Sleeper::new();

        let kept = Record {
            owner: running_worker.process(),
            engine: in_use.process(),
        };
        let list =
            std::env::temp_dir().join(format!("rune-engines-{}", crate::setup::generate_api_key()));
        let mut content = kept.line();
        content += &Record {
            owner: crashed,
            engine: left_behind.process(),
        }
        .line();
        // The number now belongs to another program, which started at another time.
        content += &Record {
            owner: crashed,
            engine: Process {
                started: reused.process().started - 1,
                ..reused.process()
            },
        }
        .line();
        content += &Record {
            owner: Process::running(std::process::id()).unwrap(),
            engine: own.process(),
        }
        .line();
        // What older versions wrote, with two numbers that ran together.
        content += &format!("{}\n\n3051225868\nnot a number\n", old_format.0.id());
        fs::write(&list, content).unwrap();

        stop_leftovers(&list);

        assert!(left_behind.stopped(), "its worker crashed");
        assert!(own.stopped(), "this worker is shutting down");
        assert!(in_use.untouched(), "its worker is still running");
        assert!(reused.untouched(), "it is another program");
        assert!(old_format.untouched(), "nothing proves what it is");
        assert_eq!(fs::read_to_string(&list).unwrap(), kept.line());
        fs::remove_file(list).unwrap();
    }
}
