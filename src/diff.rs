use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use similar::TextDiff;
use tokio::process::Command;
use walkdir::{DirEntry, WalkDir};

const MAX_SNAPSHOT_FILE_BYTES: u64 = 512 * 1024;
const MAX_SNAPSHOT_FILES_PER_ROOT: usize = 2000;
const MAX_DIFF_CHARS: usize = 60_000;

#[derive(Debug, Clone)]
struct RootBaseline {
    root: PathBuf,
    label: Option<String>,
    is_git_repo: bool,
    baseline_git_status: String,
    files: BTreeMap<PathBuf, String>,
}

/// Baseline workspace snapshot captured at the beginning of a prompt turn across one or more roots.
#[derive(Debug, Clone)]
pub struct WorkspaceBaseline {
    pub cwd: PathBuf,
    pub is_git_repo: bool,
    roots: Vec<RootBaseline>,
}

/// Ground-truth workspace delta collected programmatically after an Implementer pass.
#[derive(Debug, Clone)]
pub struct GroundTruthDiff {
    pub is_git_repo: bool,
    pub has_workspace_changes: bool,
    pub changed_files: Vec<String>,
    pub unified_diff: String,
    pub git_status: Option<String>,
    pub git_diff: Option<String>,
}

impl GroundTruthDiff {
    /// Format a clear ground-truth summary block suitable for the Reviewer model.
    pub fn format_for_reviewer(&self) -> String {
        if !self.has_workspace_changes {
            return "No workspace files were modified during this round (proposal / read-only response)."
                .to_string();
        }

        let mut out = String::new();
        out.push_str(&format!(
            "Changed files in this turn ({}):\n",
            self.changed_files.len()
        ));
        for f in &self.changed_files {
            out.push_str(&format!("- {f}\n"));
        }

        if let Some(status) = &self.git_status
            && !status.trim().is_empty()
        {
            out.push_str("\n### `git status --short`\n```\n");
            out.push_str(status.trim_end());
            out.push_str("\n```\n");
        }

        if !self.unified_diff.trim().is_empty() {
            out.push_str("\n### Exact Turn Diff (baseline -> current)\n```diff\n");
            out.push_str(self.unified_diff.trim_end());
            out.push_str("\n```\n");
        }

        if let Some(git_diff) = &self.git_diff
            && !git_diff.trim().is_empty()
            && self.unified_diff.trim().is_empty()
        {
            out.push_str("\n### `git diff`\n```diff\n");
            out.push_str(git_diff.trim_end());
            out.push_str("\n```\n");
        }

        truncate_chars(&out, MAX_DIFF_CHARS)
    }
}

impl WorkspaceBaseline {
    /// Capture the current state of a single workspace root `cwd`.
    pub async fn capture(cwd: &Path) -> Self {
        Self::capture_roots(cwd, &[]).await
    }

    /// Capture the current state of `cwd` plus any additional workspace roots (deduplicating
    /// roots that are identical or nested inside an earlier root).
    pub async fn capture_roots(cwd: &Path, additional_roots: &[PathBuf]) -> Self {
        let mut effective_roots: Vec<PathBuf> = vec![cwd.to_path_buf()];
        for extra in additional_roots {
            let extra_canon = extra.canonicalize().unwrap_or_else(|_| extra.clone());
            let already_covered = effective_roots.iter().any(|existing| {
                let existing_canon = existing.canonicalize().unwrap_or_else(|_| existing.clone());
                extra_canon.starts_with(&existing_canon)
            });
            if !already_covered {
                effective_roots.push(extra.clone());
            }
        }

        let multi_root = effective_roots.len() > 1;
        let mut roots = Vec::with_capacity(effective_roots.len());

        for root in effective_roots {
            let is_git_repo = run_git(&root, &["rev-parse", "--is-inside-work-tree"])
                .await
                .map(|s| s.trim() == "true")
                .unwrap_or(false);

            let baseline_git_status = if is_git_repo {
                run_git(&root, &["status", "--porcelain"])
                    .await
                    .unwrap_or_default()
            } else {
                String::new()
            };

            let root_owned = root.clone();
            let files = tokio::task::spawn_blocking(move || snapshot_text_files(&root_owned))
                .await
                .unwrap_or_default();

            let label = if multi_root {
                Some(
                    root.file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| root.display().to_string()),
                )
            } else {
                None
            };

            roots.push(RootBaseline {
                root,
                label,
                is_git_repo,
                baseline_git_status,
                files,
            });
        }

        let any_git = roots.iter().any(|r| r.is_git_repo);
        Self {
            cwd: cwd.to_path_buf(),
            is_git_repo: any_git,
            roots,
        }
    }

    /// Compare all workspace roots against this baseline to obtain exact turn changes.
    pub async fn collect_diff(&self) -> GroundTruthDiff {
        let mut changed_files = Vec::new();
        let mut unified_diff = String::new();
        let mut git_statuses = Vec::new();
        let mut git_diffs = Vec::new();
        let mut any_git_status_changed = false;

        for rb in &self.roots {
            let root_owned = rb.root.clone();
            let current_files =
                tokio::task::spawn_blocking(move || snapshot_text_files(&root_owned))
                    .await
                    .unwrap_or_default();

            let mut all_paths: BTreeSet<&PathBuf> = BTreeSet::new();
            for p in rb.files.keys() {
                all_paths.insert(p);
            }
            for p in current_files.keys() {
                all_paths.insert(p);
            }

            for rel in all_paths {
                let old = rb.files.get(rel);
                let new = current_files.get(rel);
                if old == new {
                    continue;
                }
                let rel_str = rel.to_string_lossy();
                let display = match &rb.label {
                    Some(lbl) => format!("{lbl}/{rel_str}"),
                    None => rel_str.into_owned(),
                };
                changed_files.push(display.clone());

                let old_text = old.map(String::as_str).unwrap_or("");
                let new_text = new.map(String::as_str).unwrap_or("");
                let old_header = if old.is_some() {
                    format!("a/{display}")
                } else {
                    "/dev/null".to_string()
                };
                let new_header = if new.is_some() {
                    format!("b/{display}")
                } else {
                    "/dev/null".to_string()
                };

                let diff = TextDiff::from_lines(old_text, new_text)
                    .unified_diff()
                    .context_radius(3)
                    .header(&old_header, &new_header)
                    .to_string();
                unified_diff.push_str(&diff);
                if !unified_diff.ends_with('\n') {
                    unified_diff.push('\n');
                }
            }

            if rb.is_git_repo {
                if let Ok(status) = run_git(&rb.root, &["status", "--short"]).await
                    && !status.trim().is_empty()
                {
                    if let Some(lbl) = &rb.label {
                        git_statuses.push(format!("# {lbl}\n{}", status.trim_end()));
                    } else {
                        git_statuses.push(status.trim_end().to_string());
                    }
                }
                let unstaged = run_git(&rb.root, &["diff"]).await.unwrap_or_default();
                let staged = run_git(&rb.root, &["diff", "--cached"])
                    .await
                    .unwrap_or_default();
                let combined = match (staged.trim().is_empty(), unstaged.trim().is_empty()) {
                    (true, true) => None,
                    (false, true) => Some(staged),
                    (true, false) => Some(unstaged),
                    (false, false) => Some(format!("{staged}\n{unstaged}")),
                };
                if let Some(d) = combined {
                    if let Some(lbl) = &rb.label {
                        git_diffs.push(format!("# {lbl}\n{}", d.trim_end()));
                    } else {
                        git_diffs.push(d);
                    }
                }
                if run_git(&rb.root, &["status", "--porcelain"])
                    .await
                    .map(|s| s != rb.baseline_git_status)
                    .unwrap_or(false)
                {
                    any_git_status_changed = true;
                }
            }
        }

        let git_status = if git_statuses.is_empty() {
            None
        } else {
            Some(git_statuses.join("\n"))
        };
        let git_diff = if git_diffs.is_empty() {
            None
        } else {
            Some(truncate_chars(&git_diffs.join("\n"), MAX_DIFF_CHARS))
        };

        let has_workspace_changes = !changed_files.is_empty() || any_git_status_changed;

        GroundTruthDiff {
            is_git_repo: self.is_git_repo,
            has_workspace_changes,
            changed_files,
            unified_diff: truncate_chars(&unified_diff, MAX_DIFF_CHARS),
            git_status,
            git_diff,
        }
    }
}

async fn run_git(cwd: &Path, args: &[&str]) -> Result<String, std::io::Error> {
    let output = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .await?;
    if !output.status.success() {
        return Err(std::io::Error::other(
            String::from_utf8_lossy(&output.stderr).to_string(),
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn should_descend(entry: &DirEntry) -> bool {
    if entry.depth() == 0 {
        return true;
    }
    let name = entry.file_name().to_string_lossy();
    !matches!(
        name.as_ref(),
        ".git" | "target" | "node_modules" | ".venv" | "venv" | "__pycache__" | ".next" | "dist"
    )
}

fn snapshot_text_files(root: &Path) -> BTreeMap<PathBuf, String> {
    let mut map = BTreeMap::new();
    let mut count = 0usize;

    for entry in WalkDir::new(root)
        .into_iter()
        .filter_entry(should_descend)
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        if count >= MAX_SNAPSHOT_FILES_PER_ROOT {
            break;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.len() > MAX_SNAPSHOT_FILE_BYTES {
            continue;
        }
        let Ok(bytes) = std::fs::read(entry.path()) else {
            continue;
        };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        if let Ok(rel) = entry.path().strip_prefix(root) {
            map.insert(rel.to_path_buf(), text);
            count += 1;
        }
    }

    map
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        return input.to_string();
    }
    let mut out: String = input.chars().take(max_chars).collect();
    out.push_str("\n... [diff truncated due to length] ...");
    out
}
