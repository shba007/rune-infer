pub(crate) mod master_panels;

use super::model_storage::StorageView;
use super::theme::*;
use crate::telemetry::{LogLine, ModelEvent, ModelEventKind, RequestPhase, RequestRecord, UiEvent};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, List, ListItem, Paragraph, Row, Sparkline, Table, Wrap};
use std::collections::{HashMap, VecDeque};
use std::time::Instant;
use tracing::Level;

#[derive(Debug, Clone)]
pub struct ModelRow {
    pub id: String,
    pub name: String,
    pub modality: String,
    pub provider: Option<String>,
    pub engine: Option<String>,
    pub locality: String,
    pub capabilities: Vec<String>,
    pub tasks: Vec<String>,
    pub total_params: Option<u64>,
    pub benchmarks: Option<crate::schema::BenchmarkMetrics>,
}

impl ModelRow {
    fn requires_live_session(&self) -> bool {
        self.provider.is_none()
            && self.engine.as_deref() == Some(crate::inference::engines::speech::NAME)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SizeCategory {
    Tiny,
    Small,
    Medium,
    Large,
    Unknown,
}

impl SizeCategory {
    pub fn from_model(id: &str, name: &str, explicit_params: Option<u64>) -> (Self, Option<u64>) {
        let p = infer_parameter_count(id, name, explicit_params);
        let cat = match p {
            Some(v) if v <= 4_000_000_000 => Self::Tiny,
            Some(v) if v <= 40_000_000_000 => Self::Small,
            Some(v) if v <= 150_000_000_000 => Self::Medium,
            Some(_) => Self::Large,
            None => Self::Unknown,
        };
        (cat, p)
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Tiny => "Tiny (≤4B)",
            Self::Small => "Small (4B–40B)",
            Self::Medium => "Medium (40B–150B)",
            Self::Large => "Large (>150B)",
            Self::Unknown => "Unknown",
        }
    }

    pub fn badge(&self) -> &'static str {
        match self {
            Self::Tiny => "TINY",
            Self::Small => "SMALL",
            Self::Medium => "MEDIUM",
            Self::Large => "LARGE",
            Self::Unknown => "-",
        }
    }
}

pub fn infer_parameter_count(id: &str, name: &str, explicit_params: Option<u64>) -> Option<u64> {
    if let Some(p) = explicit_params {
        if p > 0 {
            return Some(p);
        }
    }
    let lower = format!("{} {}", id.to_lowercase(), name.to_lowercase());
    if lower.contains("gemini-4") {
        return Some(200_000_000_000);
    }
    if lower.contains("gemini-3.8") || lower.contains("flash") {
        return Some(35_000_000_000);
    }
    if lower.contains("nemotron-3.5-super-vl") {
        return Some(120_000_000_000);
    }
    if lower.contains("minicpm-o-4") || lower.contains("minicpm-o-4_5") {
        return Some(4_500_000_000);
    }
    if lower.contains("space-bunny") || lower.contains("dots-3") || lower.contains("apodex") {
        return Some(8_000_000_000);
    }
    for token in lower.split(|c: char| !c.is_alphanumeric() && c != '.') {
        if let Some(num_str) = token.strip_suffix('b') {
            if let Ok(val) = num_str.parse::<f64>() {
                return Some((val * 1_000_000_000.0) as u64);
            }
        }
        if let Some(num_str) = token.strip_suffix('m') {
            if let Ok(val) = num_str.parse::<f64>() {
                return Some((val * 1_000_000.0) as u64);
            }
        }
    }
    if lower.contains("yolo")
        || lower.contains("depth")
        || lower.contains("sam2")
        || lower.contains("dino")
        || lower.contains("matting")
        || lower.contains("bert")
    {
        return Some(250_000_000);
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RealLifeTask {
    ImageEditing,
    VideoAndMotion,
    ThreeDAndDepth,
    CodeAndCad,
    ComputerUseAndAgent,
    AudioAndSpeech,
    ImageGeneration,
    VisionAndMultimodal,
    DetectionAndSegmentation,
    EmbeddingAndSearch,
    GeneralText,
}

impl RealLifeTask {
    pub fn display_name(&self) -> &'static str {
        match self {
            Self::ImageEditing => "Image Editing",
            Self::VideoAndMotion => "Video & Motion",
            Self::ThreeDAndDepth => "3D Modeling & Depth",
            Self::CodeAndCad => "Code & CAD",
            Self::ComputerUseAndAgent => "Computer Use & Tools",
            Self::AudioAndSpeech => "Audio & Voice",
            Self::ImageGeneration => "Image Generation",
            Self::VisionAndMultimodal => "Vision & Multimodal",
            Self::DetectionAndSegmentation => "Detection & Seg",
            Self::EmbeddingAndSearch => "Embeddings & Search",
            Self::GeneralText => "Text & Reasoning",
        }
    }

    pub fn short_badge(&self) -> &'static str {
        match self {
            Self::ImageEditing => "Image Edit",
            Self::VideoAndMotion => "Video",
            Self::ThreeDAndDepth => "3D & Depth",
            Self::CodeAndCad => "Code",
            Self::ComputerUseAndAgent => "Agent/Tools",
            Self::AudioAndSpeech => "Audio",
            Self::ImageGeneration => "Image Gen",
            Self::VisionAndMultimodal => "Vision",
            Self::DetectionAndSegmentation => "Detection",
            Self::EmbeddingAndSearch => "Embedding",
            Self::GeneralText => "Reasoning",
        }
    }

    pub fn sort_priority(&self) -> usize {
        match self {
            Self::ImageEditing => 1,
            Self::VideoAndMotion => 2,
            Self::ThreeDAndDepth => 3,
            Self::CodeAndCad => 4,
            Self::ComputerUseAndAgent => 5,
            Self::AudioAndSpeech => 6,
            Self::ImageGeneration => 7,
            Self::VisionAndMultimodal => 8,
            Self::DetectionAndSegmentation => 9,
            Self::EmbeddingAndSearch => 10,
            Self::GeneralText => 11,
        }
    }
}

pub fn classify_real_life_tasks(
    id: &str,
    tasks: &[String],
    capabilities: &[String],
) -> Vec<RealLifeTask> {
    let lower = format!("{} {} {}", id, tasks.join(" "), capabilities.join(" ")).to_lowercase();
    let mut list = Vec::new();

    if tasks
        .iter()
        .any(|t| t == "text-image-to-image" || t == "image-to-image")
        || lower.contains("image-edit")
    {
        list.push(RealLifeTask::ImageEditing);
    }
    if tasks.iter().any(|t| t == "text-video-to-text")
        || lower.contains("video tracking")
        || lower.contains("video")
    {
        list.push(RealLifeTask::VideoAndMotion);
    }
    if lower.contains("3d")
        || lower.contains("scad")
        || tasks.iter().any(|t| t == "image-to-depth")
        || capabilities
            .iter()
            .any(|c| c.eq_ignore_ascii_case("depth estimation"))
    {
        list.push(RealLifeTask::ThreeDAndDepth);
    }
    if lower.contains("code") || lower.contains("coding") || lower.contains("coder") {
        list.push(RealLifeTask::CodeAndCad);
    }
    if lower.contains("agent")
        || lower.contains("terminal")
        || lower.contains("computer use")
        || lower.contains("needle")
        || (capabilities
            .iter()
            .any(|c| c.to_lowercase().contains("tool"))
            && lower.contains("reasoning"))
    {
        list.push(RealLifeTask::ComputerUseAndAgent);
    }
    if tasks.iter().any(|t| t.contains("audio"))
        || capabilities.iter().any(|c| {
            let cl = c.to_lowercase();
            cl.contains("audio")
                || cl.contains("voice")
                || cl.contains("speech")
                || cl.contains("diarization")
        })
    {
        list.push(RealLifeTask::AudioAndSpeech);
    }
    if tasks.iter().any(|t| t == "text-to-image")
        || capabilities
            .iter()
            .any(|c| c.contains("Photorealism") || c.contains("Turbo Generation"))
    {
        list.push(RealLifeTask::ImageGeneration);
    }
    if tasks.iter().any(|t| t == "text-image-to-text")
        || capabilities
            .iter()
            .any(|c| c.eq_ignore_ascii_case("vision"))
    {
        list.push(RealLifeTask::VisionAndMultimodal);
    }
    if tasks
        .iter()
        .any(|t| t.contains("detection") || t.contains("segmentation") || t.contains("matting"))
        || capabilities.iter().any(|c| {
            let cl = c.to_lowercase();
            cl.contains("segmentation") || cl.contains("detection") || cl.contains("matting")
        })
    {
        list.push(RealLifeTask::DetectionAndSegmentation);
    }
    if tasks.iter().any(|t| t == "text-to-embedding")
        || capabilities.iter().any(|c| {
            let cl = c.to_lowercase();
            cl.contains("search") || cl.contains("retrieval") || cl.contains("embedding")
        })
    {
        list.push(RealLifeTask::EmbeddingAndSearch);
    }
    if list.is_empty() {
        list.push(RealLifeTask::GeneralText);
    }
    list
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSort {
    Default,
    IntelligenceIndex,
    FinanceIndex,
    Cost,
    Latency,
    TaskGroup,
    SizeTier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskFilter {
    All,
    ImageEditing,
    VideoAndMotion,
    ThreeDAndDepth,
    CodeAndCad,
    ComputerUseAndAgent,
    AudioAndSpeech,
    ImageGeneration,
    VisionAndMultimodal,
    DetectionAndSegmentation,
    EmbeddingAndSearch,
}

impl TaskFilter {
    pub fn short_label(&self) -> &'static str {
        match self {
            Self::All => "All Tasks",
            Self::ImageEditing => "Image Edit",
            Self::VideoAndMotion => "Video",
            Self::ThreeDAndDepth => "3D & Depth",
            Self::CodeAndCad => "Code",
            Self::ComputerUseAndAgent => "Agent/Tools",
            Self::AudioAndSpeech => "Audio",
            Self::ImageGeneration => "Image Gen",
            Self::VisionAndMultimodal => "Vision",
            Self::DetectionAndSegmentation => "Detection",
            Self::EmbeddingAndSearch => "Embedding",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeFilter {
    All,
    Large,
    Medium,
    Small,
    Tiny,
}

impl SizeFilter {
    pub fn short_label(&self) -> &'static str {
        match self {
            Self::All => "All Sizes",
            Self::Large => "Large (>150B)",
            Self::Medium => "Medium (40B-150B)",
            Self::Small => "Small (4B-40B)",
            Self::Tiny => "Tiny (≤4B)",
        }
    }
}

#[derive(Debug, Clone)]
enum Status {
    Idle,
    Loading(Instant),
    Loaded { load_ms: u64, detail: String },
    Failed(String),
}

#[derive(Debug, Clone)]
struct ModelState {
    row: ModelRow,
    installed: bool,
    download_bytes: Option<u64>,
    status: Status,
    requests: u64,
    errors: u64,
    tps_sum: f64,
    tps_n: u64,
    last_used: Option<Instant>,
    original_index: usize,
}

const MAX_LOGS: usize = 2000;
const MAX_REQUESTS: usize = 100;
const HISTORY: usize = 80;

struct App {
    models: Vec<ModelState>,
    storage: StorageView,
    model_selected: usize,
    model_sort: ModelSort,
    benchmark_view: bool,
    task_filter: TaskFilter,
    size_filter: SizeFilter,
    model_action_status: Option<String>,
    index: HashMap<String, usize>,
    requests: VecDeque<RequestRecord>,
    logs: VecDeque<LogLine>,
    tps_hist: VecDeque<u64>,
    latency_hist: VecDeque<u64>,
    total_requests: u64,
    total_errors: u64,
    vram: Option<(u64, u64)>,
    errors_only: bool,
    log_scroll: usize,
    follow: bool,
    tick: u64,
}

impl App {
    fn new() -> Self {
        Self {
            models: Vec::new(),
            storage: StorageView::default(),
            model_selected: 0,
            model_sort: ModelSort::Default,
            benchmark_view: false,
            task_filter: TaskFilter::All,
            size_filter: SizeFilter::All,
            model_action_status: None,
            index: HashMap::new(),
            requests: VecDeque::new(),
            logs: VecDeque::new(),
            tps_hist: VecDeque::new(),
            latency_hist: VecDeque::new(),
            total_requests: 0,
            total_errors: 0,
            vram: None,
            errors_only: false,
            log_scroll: 0,
            follow: true,
            tick: 0,
        }
    }

    fn model_mut(&mut self, id: &str) -> Option<&mut ModelState> {
        let i = *self.index.get(id)?;
        self.models.get_mut(i)
    }

    fn selected_model(&self) -> Option<&ModelState> {
        let indices = self.filtered_model_indices();
        let idx = *indices.get(self.model_selected)?;
        self.models.get(idx)
    }

    fn cycle_model_sort(&mut self) {
        self.model_sort = match self.model_sort {
            ModelSort::Default => ModelSort::IntelligenceIndex,
            ModelSort::IntelligenceIndex => ModelSort::FinanceIndex,
            ModelSort::FinanceIndex => ModelSort::Cost,
            ModelSort::Cost => ModelSort::Latency,
            ModelSort::Latency => ModelSort::TaskGroup,
            ModelSort::TaskGroup => ModelSort::SizeTier,
            ModelSort::SizeTier => ModelSort::Default,
        };
        self.apply_model_sort();
    }

    fn cycle_task_filter(&mut self) {
        self.task_filter = match self.task_filter {
            TaskFilter::All => TaskFilter::ImageEditing,
            TaskFilter::ImageEditing => TaskFilter::VideoAndMotion,
            TaskFilter::VideoAndMotion => TaskFilter::ThreeDAndDepth,
            TaskFilter::ThreeDAndDepth => TaskFilter::CodeAndCad,
            TaskFilter::CodeAndCad => TaskFilter::ComputerUseAndAgent,
            TaskFilter::ComputerUseAndAgent => TaskFilter::AudioAndSpeech,
            TaskFilter::AudioAndSpeech => TaskFilter::ImageGeneration,
            TaskFilter::ImageGeneration => TaskFilter::VisionAndMultimodal,
            TaskFilter::VisionAndMultimodal => TaskFilter::DetectionAndSegmentation,
            TaskFilter::DetectionAndSegmentation => TaskFilter::EmbeddingAndSearch,
            TaskFilter::EmbeddingAndSearch => TaskFilter::All,
        };
        self.model_selected = 0;
    }

    fn cycle_size_filter(&mut self) {
        self.size_filter = match self.size_filter {
            SizeFilter::All => SizeFilter::Large,
            SizeFilter::Large => SizeFilter::Medium,
            SizeFilter::Medium => SizeFilter::Small,
            SizeFilter::Small => SizeFilter::Tiny,
            SizeFilter::Tiny => SizeFilter::All,
        };
        self.model_selected = 0;
    }

    fn filtered_model_indices(&self) -> Vec<usize> {
        self.models
            .iter()
            .enumerate()
            .filter(|(_, m)| {
                let (size, _) =
                    SizeCategory::from_model(&m.row.id, &m.row.name, m.row.total_params);
                let size_match = match self.size_filter {
                    SizeFilter::All => true,
                    SizeFilter::Large => size == SizeCategory::Large,
                    SizeFilter::Medium => size == SizeCategory::Medium,
                    SizeFilter::Small => size == SizeCategory::Small,
                    SizeFilter::Tiny => size == SizeCategory::Tiny,
                };
                let tasks = classify_real_life_tasks(&m.row.id, &m.row.tasks, &m.row.capabilities);
                let task_match = match self.task_filter {
                    TaskFilter::All => true,
                    TaskFilter::ImageEditing => tasks.contains(&RealLifeTask::ImageEditing),
                    TaskFilter::VideoAndMotion => tasks.contains(&RealLifeTask::VideoAndMotion),
                    TaskFilter::ThreeDAndDepth => tasks.contains(&RealLifeTask::ThreeDAndDepth),
                    TaskFilter::CodeAndCad => tasks.contains(&RealLifeTask::CodeAndCad),
                    TaskFilter::ComputerUseAndAgent => {
                        tasks.contains(&RealLifeTask::ComputerUseAndAgent)
                    }
                    TaskFilter::AudioAndSpeech => tasks.contains(&RealLifeTask::AudioAndSpeech),
                    TaskFilter::ImageGeneration => tasks.contains(&RealLifeTask::ImageGeneration),
                    TaskFilter::VisionAndMultimodal => {
                        tasks.contains(&RealLifeTask::VisionAndMultimodal)
                    }
                    TaskFilter::DetectionAndSegmentation => {
                        tasks.contains(&RealLifeTask::DetectionAndSegmentation)
                    }
                    TaskFilter::EmbeddingAndSearch => {
                        tasks.contains(&RealLifeTask::EmbeddingAndSearch)
                    }
                };
                size_match && task_match
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn apply_model_sort(&mut self) {
        let selected_id = self
            .models
            .get(self.model_selected)
            .map(|m| m.row.id.clone());
        match self.model_sort {
            ModelSort::Default => {
                self.models.sort_by_key(|m| m.original_index);
            }
            ModelSort::IntelligenceIndex => {
                self.models.sort_by(|a, b| {
                    let score_a = a
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.score)
                        .unwrap_or(0.0);
                    let score_b = b
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.score)
                        .unwrap_or(0.0);
                    score_b
                        .partial_cmp(&score_a)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            ModelSort::FinanceIndex => {
                self.models.sort_by(|a, b| {
                    let score_a = a
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.domains.as_ref().and_then(|d| d.finance_and_accounting))
                        .unwrap_or(0.0);
                    let score_b = b
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.domains.as_ref().and_then(|d| d.finance_and_accounting))
                        .unwrap_or(0.0);
                    score_b
                        .partial_cmp(&score_a)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            ModelSort::Cost => {
                self.models.sort_by(|a, b| {
                    let cost_a = a
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.cost_per_task_usd)
                        .unwrap_or(999.0);
                    let cost_b = b
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.cost_per_task_usd)
                        .unwrap_or(999.0);
                    cost_a
                        .partial_cmp(&cost_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            ModelSort::Latency => {
                self.models.sort_by(|a, b| {
                    let time_a = a
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.time_per_task_minutes)
                        .unwrap_or(999.0);
                    let time_b = b
                        .row
                        .benchmarks
                        .as_ref()
                        .and_then(|bm| bm.time_per_task_minutes)
                        .unwrap_or(999.0);
                    time_a
                        .partial_cmp(&time_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            ModelSort::TaskGroup => {
                self.models.sort_by(|a, b| {
                    let tasks_a =
                        classify_real_life_tasks(&a.row.id, &a.row.tasks, &a.row.capabilities);
                    let tasks_b =
                        classify_real_life_tasks(&b.row.id, &b.row.tasks, &b.row.capabilities);
                    let prio_a = tasks_a
                        .first()
                        .copied()
                        .unwrap_or(RealLifeTask::GeneralText)
                        .sort_priority();
                    let prio_b = tasks_b
                        .first()
                        .copied()
                        .unwrap_or(RealLifeTask::GeneralText)
                        .sort_priority();
                    prio_a
                        .cmp(&prio_b)
                        .then_with(|| a.original_index.cmp(&b.original_index))
                });
            }
            ModelSort::SizeTier => {
                self.models.sort_by(|a, b| {
                    let (size_a, p_a) =
                        SizeCategory::from_model(&a.row.id, &a.row.name, a.row.total_params);
                    let (size_b, p_b) =
                        SizeCategory::from_model(&b.row.id, &b.row.name, b.row.total_params);
                    size_b
                        .cmp(&size_a)
                        .then_with(|| p_b.unwrap_or(0).cmp(&p_a.unwrap_or(0)))
                });
            }
        }
        self.index.clear();
        for (i, m) in self.models.iter().enumerate() {
            self.index.insert(m.row.id.clone(), i);
        }
        if let Some(id) = selected_id {
            if let Some(&new_pos) = self.index.get(&id) {
                self.model_selected = new_pos;
            }
        }
    }

    fn on_event(&mut self, ev: UiEvent) {
        match ev {
            UiEvent::Log(l) => {
                if self.logs.len() >= MAX_LOGS {
                    self.logs.pop_front();
                }
                self.logs.push_back(l);
            }
            UiEvent::Model(m) => self.on_model(m),
            UiEvent::Request(r) => self.on_request(r),
        }
    }

    fn on_model(&mut self, e: ModelEvent) {
        if let Some(m) = self.model_mut(&e.model) {
            m.status = match e.kind {
                ModelEventKind::Loading => Status::Loading(Instant::now()),
                ModelEventKind::Loaded => Status::Loaded {
                    load_ms: e.duration_ms.unwrap_or(0),
                    detail: e.detail,
                },
                ModelEventKind::Evicted => Status::Idle,
                ModelEventKind::Failed => Status::Failed(e.detail),
            };
        }
    }

    fn on_request(&mut self, r: RequestRecord) {
        let existing = (r.id != 0)
            .then(|| self.requests.iter().position(|entry| entry.id == r.id))
            .flatten();
        if existing.is_some_and(|i| self.requests[i].phase.is_finished()) {
            return;
        }
        let finished = r.phase.is_finished();
        if !finished {
            if let Some(i) = existing {
                let timestamp = self.requests[i].ts.clone();
                self.requests[i] = r;
                self.requests[i].ts = timestamp;
            } else {
                self.requests.push_back(r);
            }
            return;
        }
        self.total_requests += 1;
        let failed = r.status >= 400 || r.error.is_some();
        if failed {
            self.total_errors += 1;
        }
        let tps = r.tokens_per_second();
        if let Some(m) = self.model_mut(&r.model) {
            m.requests += 1;
            m.last_used = Some(Instant::now());
            if failed {
                m.errors += 1;
            }
            if let Some(t) = tps {
                m.tps_sum += t;
                m.tps_n += 1;
            }
        }
        if let Some(t) = tps {
            push_capped(&mut self.tps_hist, (t * 1000.0).round() as u64, HISTORY);
        }
        if !failed {
            push_capped(&mut self.latency_hist, r.latency_ms, HISTORY);
        }
        if let Some(i) = existing {
            let timestamp = self.requests[i].ts.clone();
            self.requests[i] = r;
            self.requests[i].ts = timestamp;
        } else {
            self.requests.push_back(r);
        }
        while self.requests.len() > MAX_REQUESTS {
            let Some(i) = self.requests.iter().position(|r| r.phase.is_finished()) else {
                break;
            };
            self.requests.remove(i);
        }
    }
}

fn push_capped(q: &mut VecDeque<u64>, v: u64, cap: usize) {
    if q.len() >= cap {
        q.pop_front();
    }
    q.push_back(v);
}

fn displayed_load_detail(detail: &str) -> String {
    let engine = detail.split(" · ").next().unwrap_or(detail);
    let label = crate::engine_inventory::display_name(engine);
    format!("{label}{}", &detail[engine.len()..])
}

fn render_model_row<'a>(app: &App, idx: usize) -> Row<'a> {
    let m = &app.models[idx];
    let (icon, color, extra) = match &m.status {
        Status::Idle => ("·".to_string(), DIM, String::new()),
        Status::Loading(since) => (
            spinner(app.tick).to_string(),
            ACCENT,
            format!(" loading {:.1}s", since.elapsed().as_secs_f32()),
        ),
        Status::Loaded { load_ms, detail } => (
            "●".to_string(),
            OK,
            format!(
                " · loaded{}{}",
                if *load_ms == 0 {
                    String::new()
                } else {
                    format!(" in {:.1}s", *load_ms as f64 / 1000.0)
                },
                if detail.is_empty() {
                    String::new()
                } else {
                    format!(" · {}", displayed_load_detail(detail))
                }
            ),
        ),
        Status::Failed(_) => ("×".to_string(), ERR, " failed".to_string()),
    };
    let avg = if m.tps_n > 0 {
        format!("{:.1}", m.tps_sum / m.tps_n as f64)
    } else {
        "–".into()
    };
    Row::new([
        Cell::from(icon).style(Style::new().fg(color)),
        Cell::from(format!("{}{}", m.row.id, extra)),
        Cell::from(m.row.modality.clone()).style(Style::new().fg(DIM)),
        Cell::from(
            m.row
                .provider
                .clone()
                .or_else(|| {
                    m.row
                        .engine
                        .as_deref()
                        .map(crate::engine_inventory::display_name)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| "local".into()),
        )
        .style(Style::new().fg(DIM)),
        Cell::from(m.requests.to_string()),
        Cell::from(m.errors.to_string()).style(if m.errors > 0 {
            Style::new().fg(ERR)
        } else {
            Style::new()
        }),
        Cell::from(avg),
    ])
}

fn draw_models(f: &mut Frame, area: Rect, app: &App) {
    let loaded = app
        .models
        .iter()
        .filter(|m| matches!(m.status, Status::Loaded { .. }))
        .count();
    let block = panel(format!(
        " Models · {} configured · {} loaded ",
        app.models.len(),
        loaded
    ));

    if app.models.is_empty() {
        let msg = Paragraph::new(vec![
            Line::from(""),
            Line::styled("  No models configured yet.", Style::new().fg(WARN)),
            Line::from(""),
            Line::from(format!("  Edit {}", "the master catalog")),
            Line::from("  or register a Rune Infer worker."),
        ])
        .block(block);
        f.render_widget(msg, area);
        return;
    }

    let header = Row::new(["", "Model", "Type", "Source", "Reqs", "Err", "tok/s"])
        .style(Style::new().fg(DIM).add_modifier(Modifier::BOLD));

    let mut display_indices: Vec<usize> = (0..app.models.len()).collect();
    display_indices.sort_by(|&a, &b| {
        let ma = &app.models[a];
        let mb = &app.models[b];

        let priority_a = match &ma.status {
            Status::Loading(_) => 0,
            Status::Loaded { .. } => 1,
            Status::Failed(_) => 2,
            Status::Idle if ma.requests > 0 => 3,
            Status::Idle => 4,
        };
        let priority_b = match &mb.status {
            Status::Loading(_) => 0,
            Status::Loaded { .. } => 1,
            Status::Failed(_) => 2,
            Status::Idle if mb.requests > 0 => 3,
            Status::Idle => 4,
        };

        priority_a
            .cmp(&priority_b)
            .then_with(|| mb.last_used.cmp(&ma.last_used))
            .then_with(|| mb.requests.cmp(&ma.requests))
            .then_with(|| a.cmp(&b))
    });

    let mut active_indices = Vec::new();
    let mut idle_indices = Vec::new();
    for &idx in &display_indices {
        let m = &app.models[idx];
        if matches!(
            m.status,
            Status::Loading(_) | Status::Loaded { .. } | Status::Failed(_)
        ) || m.requests > 0
        {
            active_indices.push(idx);
        } else {
            idle_indices.push(idx);
        }
    }

    let mut rows: Vec<Row> = Vec::new();
    for idx in active_indices {
        rows.push(render_model_row(app, idx));
    }

    if idle_indices.len() > 1 {
        rows.push(Row::new([
            Cell::from("·").style(Style::new().fg(DIM)),
            Cell::from(format!("+ {} MORE · NO TRAFFIC", idle_indices.len()))
                .style(Style::new().fg(DIM)),
            Cell::from("–").style(Style::new().fg(DIM)),
            Cell::from("m to list all").style(Style::new().fg(DIM)),
            Cell::from("0").style(Style::new().fg(DIM)),
            Cell::from("0").style(Style::new().fg(DIM)),
            Cell::from("–").style(Style::new().fg(DIM)),
        ]));
    } else {
        for idx in idle_indices {
            rows.push(render_model_row(app, idx));
        }
    }
    let table = Table::new(
        rows,
        [
            Constraint::Length(2),
            Constraint::Min(18),
            Constraint::Length(14),
            Constraint::Length(18),
            Constraint::Length(5),
            Constraint::Length(4),
            Constraint::Length(7),
        ],
    )
    .header(header)
    .block(block);
    f.render_widget(table, area);

    if let Some(m) = app
        .models
        .iter()
        .find(|m| matches!(m.status, Status::Failed(_)))
    {
        if let Status::Failed(msg) = &m.status {
            let r = Rect {
                x: area.x + 2,
                y: area.bottom().saturating_sub(2),
                width: area.width.saturating_sub(4),
                height: 1,
            };
            f.render_widget(
                Paragraph::new(Span::styled(
                    format!("✗ {}: {}", m.row.id, msg),
                    Style::new().fg(ERR),
                )),
                r,
            );
        }
    }
}

fn draw_stats(f: &mut Frame, area: Rect, app: &App) {
    let block = panel(" Performance ");
    let inner = block.inner(area);
    f.render_widget(block, area);

    let [vram, nums, tps, lat] = Layout::vertical([
        Constraint::Length(2),
        Constraint::Length(2),
        Constraint::Min(3),
        Constraint::Min(3),
    ])
    .areas(inner);

    let reading = app.vram;
    match reading {
        Some((used, total)) if total > 0 => {
            let ratio = (used as f64 / total as f64).clamp(0.0, 1.0);
            let color = if ratio > 0.95 { ERR } else { ACCENT };
            let dot_count = 16usize;
            let filled = ((ratio * dot_count as f64).round() as usize).min(dot_count);
            let dots = "•".repeat(filled) + &"·".repeat(dot_count - filled);
            f.render_widget(
                Paragraph::new(Line::from(vec![
                    Span::styled("VRAM  ", Style::new().fg(DIM)),
                    Span::styled(dots, Style::new().fg(color)),
                    Span::styled(
                        format!("  {} / {}", human_bytes(used), human_bytes(total)),
                        Style::new().fg(DIM),
                    ),
                ])),
                Rect { height: 1, ..vram },
            );
        }
        _ => f.render_widget(
            Paragraph::new(Span::styled("VRAM: no GPU detected", Style::new().fg(DIM))),
            Rect { height: 1, ..vram },
        ),
    }

    let avg_latency = if app.latency_hist.is_empty() {
        0.0
    } else {
        (app.latency_hist.iter().sum::<u64>() as f64 / app.latency_hist.len() as f64) / 1000.0
    };
    let err_style = if app.total_errors > 0 {
        Style::new().fg(ERR)
    } else {
        Style::new().fg(DIM)
    };
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::raw(format!("Requests {}  ", app.total_requests)),
            Span::styled(format!("Errors {}  ", app.total_errors), err_style),
            Span::styled(format!("Avg {:.2}s", avg_latency), Style::new().fg(DIM)),
        ])),
        nums,
    );

    let latest_tps = app
        .tps_hist
        .back()
        .map(|value| format!("{:.1}", *value as f64 / 1000.0))
        .unwrap_or_else(|| "–".into());
    let tps_data: Vec<u64> = app.tps_hist.iter().copied().collect();
    f.render_widget(
        Sparkline::default()
            .bar_set(sparkline_bar_set())
            .block(ratatui::widgets::Block::default().title(Span::styled(
                format!("Generation speed · last {latest_tps} tok/s"),
                Style::new().fg(DIM),
            )))
            .style(Style::new().fg(ACCENT))
            .data(&tps_data),
        tps,
    );
    let lat_data: Vec<u64> = app.latency_hist.iter().copied().collect();
    f.render_widget(
        Sparkline::default()
            .bar_set(sparkline_bar_set())
            .block(
                ratatui::widgets::Block::default()
                    .title(Span::styled("Latency (ms)", Style::new().fg(DIM))),
            )
            .style(Style::new().fg(DIM))
            .data(&lat_data),
        lat,
    );
}

fn draw_all_models(f: &mut Frame, area: Rect, app: &App) {
    let [table_area, details] =
        Layout::vertical([Constraint::Min(4), Constraint::Length(7)]).areas(area);
    let sort_label = match app.model_sort {
        ModelSort::Default => "Default",
        ModelSort::IntelligenceIndex => "Intel Index ↓",
        ModelSort::FinanceIndex => "Finance Index ↓",
        ModelSort::Cost => "Cost / Task ↑",
        ModelSort::Latency => "Time / Task ↑",
        ModelSort::TaskGroup => "Task Group",
        ModelSort::SizeTier => "AA Size Tier ↓",
    };
    let view_label = if app.benchmark_view {
        "Benchmarks"
    } else {
        "Capabilities"
    };

    let indices = app.filtered_model_indices();
    let total_shown = indices.len();
    let selected_pos = if total_shown == 0 {
        0
    } else {
        app.model_selected.min(total_shown.saturating_sub(1))
    };

    let filter_info = match (app.task_filter, app.size_filter) {
        (TaskFilter::All, SizeFilter::All) => format!("{} models", app.models.len()),
        (tf, SizeFilter::All) => format!(
            "{}/{} shown · [g] Task: {}",
            total_shown,
            app.models.len(),
            tf.short_label()
        ),
        (TaskFilter::All, sf) => format!(
            "{}/{} shown · [z] Size: {}",
            total_shown,
            app.models.len(),
            sf.short_label()
        ),
        (tf, sf) => format!(
            "{}/{} shown · [g] {} · [z] {}",
            total_shown,
            app.models.len(),
            tf.short_label(),
            sf.short_label()
        ),
    };
    let block = panel(format!(
        " Models Catalog · {} · [s] Sort: {} · [b] View: {} ",
        filter_info, sort_label, view_label
    ));

    let header = if app.benchmark_view {
        Row::new([
            "",
            "Model ID / Name",
            "Locality",
            "AA Size",
            "Primary Task",
            "Benchmark Index",
            "Mode (Effort)",
            "Cost / Task",
            "Time / Task",
            "Status",
        ])
        .style(Style::new().fg(DIM).add_modifier(Modifier::BOLD))
    } else {
        Row::new([
            "",
            "Model ID / Name",
            "Locality",
            "AA Size",
            "Primary Task",
            "Capabilities",
            "Provider / Engine",
            "Reqs",
            "Status",
        ])
        .style(Style::new().fg(DIM).add_modifier(Modifier::BOLD))
    };

    let visible = table_area.height.saturating_sub(3) as usize;
    let start = selected_pos.saturating_add(1).saturating_sub(visible);
    let rows = indices
        .iter()
        .copied()
        .enumerate()
        .skip(start)
        .take(visible)
        .map(|(list_idx, model_idx)| {
            let m = &app.models[model_idx];
            let (icon, color, status_text) = match &m.status {
                _ if !m.installed && m.download_bytes.is_some() => ("·", DIM, "INSTALL"),
                _ if m.row.requires_live_session() => ("·", ACCENT, "LIVE"),
                Status::Idle => ("·", DIM, "IDLE"),
                Status::Loading(_) => (spinner(app.tick), ACCENT, "LOADING"),
                Status::Loaded { .. } => ("●", OK, "LOADED"),
                Status::Failed(_) => ("×", ERR, "FAILED"),
            };

            let locality_style = if m.row.locality == "LOCAL" {
                Style::new().fg(OK)
            } else {
                Style::new().fg(ACCENT)
            };

            let indicator = if list_idx == selected_pos { ">" } else { icon };
            let name_style = if m.installed {
                Style::new().fg(super::theme::INSTALLED)
            } else {
                Style::default()
            };
            let name = Cell::from(format!("{} ({})", m.row.id, m.row.name)).style(name_style);

            let (size_cat, _) =
                SizeCategory::from_model(&m.row.id, &m.row.name, m.row.total_params);
            let size_style = match size_cat {
                SizeCategory::Large => Style::new().fg(ERR),
                SizeCategory::Medium => Style::new().fg(WARN),
                SizeCategory::Small => Style::new().fg(ACCENT),
                SizeCategory::Tiny => Style::new().fg(OK),
                SizeCategory::Unknown => Style::new().fg(DIM),
            };
            let tasks = classify_real_life_tasks(&m.row.id, &m.row.tasks, &m.row.capabilities);
            let primary_task = tasks.first().copied().unwrap_or(RealLifeTask::GeneralText);
            let task_style = Style::new().fg(ACCENT);

            if app.benchmark_view {
                let bench_str = if let Some(b) = &m.row.benchmarks {
                    if let Some(score) = b.score {
                        let unit = b.unit.as_deref().unwrap_or("");
                        let name = b.index_name.as_deref().unwrap_or("Index");
                        if unit.is_empty() {
                            format!("{score:.1} ({name})")
                        } else {
                            format!("{score:.1} {unit}")
                        }
                    } else {
                        "-".into()
                    }
                } else {
                    "-".into()
                };

                let mode_str = if let Some(b) = &m.row.benchmarks {
                    let m_str = b.mode.as_deref().unwrap_or("-");
                    let eff = b.reasoning_effort.as_deref().unwrap_or("-");
                    if eff != "-" && eff != "none" {
                        format!("{m_str} ({eff})")
                    } else {
                        m_str.into()
                    }
                } else {
                    "-".into()
                };

                let cost_str = if let Some(b) = &m.row.benchmarks {
                    if let Some(c) = b.cost_per_task_usd {
                        if c == 0.0 {
                            "$0.00".into()
                        } else {
                            format!("${:.2}", c)
                        }
                    } else {
                        "-".into()
                    }
                } else {
                    "-".into()
                };

                let time_str = if let Some(b) = &m.row.benchmarks {
                    if let Some(t) = b.time_per_task_minutes {
                        format!("{:.2}m", t)
                    } else {
                        "-".into()
                    }
                } else {
                    "-".into()
                };

                Row::new([
                    Cell::from(indicator).style(Style::new().fg(color)),
                    name,
                    Cell::from(m.row.locality.clone()).style(locality_style),
                    Cell::from(size_cat.badge()).style(size_style),
                    Cell::from(primary_task.short_badge()).style(task_style),
                    Cell::from(bench_str).style(Style::new().fg(ACCENT)),
                    Cell::from(mode_str).style(Style::new().fg(DIM)),
                    Cell::from(cost_str),
                    Cell::from(time_str),
                    Cell::from(status_text).style(Style::new().fg(color)),
                ])
            } else {
                let has_cap = |prefix: &str| {
                    m.row
                        .capabilities
                        .iter()
                        .any(|c| c.to_lowercase().contains(prefix))
                };
                let chat_dot = if has_cap("chat") || has_cap("text") {
                    "●"
                } else {
                    "○"
                };
                let vision_dot = if has_cap("vision") { "●" } else { "○" };
                let tools_dot = if has_cap("tool") { "●" } else { "○" };
                let audio_dot =
                    if m.row.requires_live_session() || has_cap("audio") || has_cap("speech") {
                        "●"
                    } else {
                        "○"
                    };
                let image_dot = if has_cap("image") { "●" } else { "○" };
                let cap_str = format!(
                    "C:{chat_dot} V:{vision_dot} T:{tools_dot} A:{audio_dot} I:{image_dot}"
                );

                Row::new([
                    Cell::from(indicator).style(Style::new().fg(color)),
                    name,
                    Cell::from(m.row.locality.clone()).style(locality_style),
                    Cell::from(size_cat.badge()).style(size_style),
                    Cell::from(primary_task.short_badge()).style(task_style),
                    Cell::from(cap_str).style(Style::new().fg(DIM)),
                    Cell::from(
                        m.row
                            .provider
                            .clone()
                            .or_else(|| {
                                m.row
                                    .engine
                                    .as_deref()
                                    .map(crate::engine_inventory::display_name)
                                    .map(str::to_owned)
                            })
                            .unwrap_or_else(|| "local".into()),
                    )
                    .style(Style::new().fg(DIM)),
                    Cell::from(m.requests.to_string()),
                    Cell::from(status_text).style(Style::new().fg(color)),
                ])
            }
        });

    let table = Table::new(
        rows,
        if app.benchmark_view {
            vec![
                Constraint::Length(2),
                Constraint::Min(22),
                Constraint::Length(7),
                Constraint::Length(7),
                Constraint::Length(13),
                Constraint::Length(16),
                Constraint::Length(14),
                Constraint::Length(10),
                Constraint::Length(10),
                Constraint::Length(8),
            ]
        } else {
            vec![
                Constraint::Length(2),
                Constraint::Min(22),
                Constraint::Length(7),
                Constraint::Length(7),
                Constraint::Length(13),
                Constraint::Length(20),
                Constraint::Length(15),
                Constraint::Length(5),
                Constraint::Length(8),
            ]
        },
    )
    .header(header)
    .block(block);
    f.render_widget(table, table_area);
    let selected = indices
        .get(selected_pos)
        .and_then(|&idx| app.models.get(idx));
    let detail = selected
        .map(|model| {
            let status = match &model.status {
                _ if !model.installed && model.download_bytes.is_some() => format!(
                    "{} download",
                    super::theme::human_bytes(model.download_bytes.unwrap_or_default())
                ),
                _ if model.row.requires_live_session() => "Live dialogue".into(),
                Status::Failed(error) => format!("Failed: {error}"),
                Status::Loaded { detail, .. } => {
                    format!("Loaded: {}", displayed_load_detail(detail))
                }
                _ => String::new(),
            };
            let (size_cat, inferred_params) =
                SizeCategory::from_model(&model.row.id, &model.row.name, model.row.total_params);
            let size_detail = if let Some(p) = inferred_params {
                let p_str = if p >= 1_000_000_000 {
                    format!("{:.1}B", p as f64 / 1_000_000_000.0)
                } else {
                    format!("{:.0}M", p as f64 / 1_000_000.0)
                };
                format!(
                    "AA Size Tier: {} ({} params)",
                    size_cat.display_name(),
                    p_str
                )
            } else {
                format!("AA Size Tier: {}", size_cat.display_name())
            };
            let all_tasks =
                classify_real_life_tasks(&model.row.id, &model.row.tasks, &model.row.capabilities);
            let tasks_str = all_tasks
                .iter()
                .map(|t| t.display_name())
                .collect::<Vec<_>>()
                .join(", ");
            let task_detail = format!("Real-Life Tasks: {}", tasks_str);
            let meta_line = format!("{} · {}", size_detail, task_detail);

            let bench_str = if let Some(b) = &model.row.benchmarks {
                let primary = if let Some(score) = b.score {
                    let name = b.index_name.as_deref().unwrap_or("Index");
                    let unit = b.unit.as_deref().unwrap_or("");
                    if unit.is_empty() {
                        format!("{name}: {score:.1}")
                    } else {
                        format!("{name}: {score:.1} {unit}")
                    }
                } else {
                    "No benchmark score".into()
                };
                let domains = b.domains.as_ref().map(|d| {
                    format!(
                        " | Domains: Fin: {:.0}, Ops: {:.0}, Legal: {:.0}, Eng: {:.0}, Med: {:.0}",
                        d.finance_and_accounting.unwrap_or(0.0),
                        d.strategy_and_ops.unwrap_or(0.0),
                        d.legal.unwrap_or(0.0),
                        d.engineering.unwrap_or(0.0),
                        d.healthcare_and_medical.unwrap_or(0.0)
                    )
                }).unwrap_or_default();
                format!(
                    "{} · Mode: {} ({}) · Cost: ${:.2} · Latency: {:.2}m · Tokens: {}{}",
                    primary,
                    b.mode.as_deref().unwrap_or("default"),
                    b.reasoning_effort.as_deref().unwrap_or("none"),
                    b.cost_per_task_usd.unwrap_or(0.0),
                    b.time_per_task_minutes.unwrap_or(0.0),
                    b.output_tokens_per_task.unwrap_or(0),
                    domains
                )
            } else {
                "No benchmark metrics recorded".into()
            };
            let action_status = if !model.installed && model.download_bytes.is_some() {
                "Press i to download and configure on this worker."
            } else if model.row.requires_live_session() {
                "Start a call with scripts/voice-call.mjs or connect to /v1/live/sessions."
            } else {
                app.model_action_status.as_deref().unwrap_or(
                    "[s: Sort | b: View | g: Filter Task | z: Filter AA Size | Enter: Load/Unload]",
                )
            };
            if status.is_empty() {
                format!(
                    "{}\n{}\n{}\n{}",
                    model.row.id, meta_line, bench_str, action_status
                )
            } else {
                format!(
                    "{} ({})\n{}\n{}\n{}",
                    model.row.id, status, meta_line, bench_str, action_status
                )
            }
        })
        .unwrap_or_else(|| "No models matching current filters".into());
    f.render_widget(
        Paragraph::new(detail)
            .wrap(Wrap { trim: false })
            .block(panel(" Model controls ")),
        details,
    );
}

fn draw_requests(f: &mut Frame, area: Rect, app: &App) {
    let block = panel(" Recent requests ");
    if app.requests.is_empty() {
        f.render_widget(
            Paragraph::new(Span::styled(
                "  Waiting for requests… point an OpenAI client at this server.",
                Style::new().fg(DIM),
            ))
            .block(block),
            area,
        );
        return;
    }
    let detailed = area.width >= 100;
    let columns = if detailed {
        vec!["Time", "Model", "Status", "Latency", "In", "Out", "tok/s"]
    } else {
        vec!["Time", "Model", "Status", "Latency"]
    };
    let header = Row::new(columns).style(Style::new().fg(DIM).add_modifier(Modifier::BOLD));
    let visible = area.height.saturating_sub(3) as usize;
    let rows: Vec<Row> = app
        .requests
        .iter()
        .rev()
        .take(visible)
        .map(|r| {
            let finished = r.phase.is_finished();
            let ok = r.status < 400 && r.error.is_none();
            let status = match r.phase {
                RequestPhase::Incoming => "INCOMING".to_string(),
                RequestPhase::Processing => "PROCESSING".to_string(),
                _ if ok => format!("{} SUCCEEDED", r.status),
                _ => format!("{} FAILED", r.status),
            };
            let mut cells = vec![
                Cell::from(r.ts.clone()).style(Style::new().fg(DIM)),
                Cell::from(r.model.clone()),
                Cell::from(status).style(Style::new().fg(if !finished {
                    ACCENT
                } else if ok {
                    OK
                } else {
                    ERR
                })),
                Cell::from(if finished {
                    format!("{:.2}s", r.latency_ms as f64 / 1000.0)
                } else {
                    "–".into()
                }),
            ];
            if detailed {
                cells.extend([
                    Cell::from(if finished && r.prompt_tokens > 0 {
                        r.prompt_tokens.to_string()
                    } else {
                        "–".into()
                    }),
                    Cell::from(if finished && r.completion_tokens > 0 {
                        r.completion_tokens.to_string()
                    } else {
                        "–".into()
                    }),
                    Cell::from(
                        r.tokens_per_second()
                            .filter(|_| finished)
                            .map(|t| format!("{t:.1}"))
                            .unwrap_or("–".into()),
                    ),
                ]);
            }
            Row::new(cells)
        })
        .collect();
    let mut widths = vec![
        Constraint::Length(9),
        Constraint::Min(12),
        Constraint::Length(14),
        Constraint::Length(8),
    ];
    if detailed {
        widths.extend([
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(8),
        ]);
    }
    f.render_widget(Table::new(rows, widths).header(header).block(block), area);
}

fn level_style(l: Level, msg: &str) -> Style {
    if msg.to_lowercase().contains("idle") {
        return Style::new().fg(DIM);
    }
    match l {
        Level::ERROR => Style::new().fg(ERR).add_modifier(Modifier::BOLD),
        Level::WARN => Style::new().fg(DIM),
        Level::INFO => Style::new(),
        _ => Style::new().fg(DIM),
    }
}

fn log_item(l: &LogLine) -> ListItem<'static> {
    ListItem::new(Line::from(vec![
        Span::styled(format!("{} ", l.ts), Style::new().fg(DIM)),
        Span::styled(format!("{:<5} ", l.level), level_style(l.level, &l.message)),
        Span::styled(l.message.clone(), level_style(l.level, &l.message)),
    ]))
}

fn draw_recent_logs(f: &mut Frame, area: Rect, app: &App) {
    let h = area.height.saturating_sub(2) as usize;
    let items: Vec<ListItem> = app
        .logs
        .iter()
        .filter(|l| {
            l.level <= Level::INFO
                && l.target != "llama_server"
                && !l.target.starts_with("tower_http")
        })
        .rev()
        .take(h)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(log_item)
        .collect();
    f.render_widget(List::new(items).block(panel(" Activity ")), area);
}

fn draw_logs(f: &mut Frame, area: Rect, app: &mut App) {
    let filtered: Vec<&LogLine> = app
        .logs
        .iter()
        .filter(|l| {
            if app.errors_only {
                l.level <= Level::WARN
            } else {
                true
            }
        })
        .collect();
    let h = area.height.saturating_sub(2) as usize;
    let max_start = filtered.len().saturating_sub(h);
    if app.follow {
        app.log_scroll = max_start;
    } else {
        app.log_scroll = app.log_scroll.min(max_start);
        if app.log_scroll == max_start {
            app.follow = true;
        }
    }
    let items: Vec<ListItem> = filtered
        .iter()
        .skip(app.log_scroll)
        .take(h)
        .map(|l| log_item(l))
        .collect();
    let title = format!(
        " Logs · {} lines{}{} ",
        filtered.len(),
        if app.errors_only {
            " · errors+warnings only"
        } else {
            ""
        },
        if app.follow {
            " · following"
        } else {
            " · paused"
        }
    );
    f.render_widget(List::new(items).block(panel(title)), area);
}
