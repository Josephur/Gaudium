//! Token and occurrence handling shared by the task parsers.

use std::collections::HashSet;
use std::path::PathBuf;

pub(super) struct Arguments<'a> {
    args: &'a [String],
    explicit_task: bool,
    next: usize,
    flag: &'a str,
    attached: Option<&'a str>,
    scope: Option<String>,
    repeatable: bool,
    seen: HashSet<(&'a str, Option<String>)>,
}

impl<'a> Arguments<'a> {
    pub(super) fn new(args: &'a [String], explicit_task: bool) -> Self {
        Self {
            args,
            explicit_task,
            next: 0,
            flag: "",
            attached: None,
            scope: None,
            repeatable: false,
            seen: HashSet::new(),
        }
    }

    pub(super) fn next(&mut self) -> Option<(&'a str, usize)> {
        let i = self.next;
        let word = self.args.get(i)?.as_str();
        self.next += 1;
        (self.flag, self.attached) = match word.split_once('=') {
            Some((flag, value)) if self.explicit_task && flag.starts_with("--") => {
                (flag, Some(value))
            }
            _ => (word, None),
        };
        Some((self.flag, i))
    }

    /// A required value. Explicit tasks accept `--flag=value` for paths that start with a dash.
    /// Legacy routes retain separate, option-shaped values.
    pub(super) fn value(&mut self) -> Result<String, String> {
        self.take_value(false)
    }

    pub(super) fn path(&mut self) -> Result<PathBuf, String> {
        let value = self.value()?;
        if self.explicit_task && value.is_empty() {
            return Err(format!("missing value for {}", self.flag));
        }
        Ok(PathBuf::from(value))
    }

    /// Text is literal even if it spells an option or a request for help.
    pub(super) fn text(&mut self) -> Result<String, String> {
        self.take_value(true)
    }

    pub(super) fn peek_value(&self) -> Option<&str> {
        self.attached
            .or_else(|| self.args.get(self.next).map(String::as_str))
    }

    fn take_value(&mut self, literal: bool) -> Result<String, String> {
        if let Some(value) = self.attached.take() {
            return Ok(value.to_owned());
        }
        let value = self.args.get(self.next).filter(|value| {
            literal
                || !self.explicit_task
                || !(value.starts_with("--") || matches!(value.as_str(), "-h" | "-v"))
        });
        let value = value.ok_or_else(|| format!("missing value for {}", self.flag))?;
        self.next += 1;
        Ok(value.clone())
    }

    pub(super) fn optional_text(&mut self) -> Option<String> {
        if let Some(value) = self.attached.take() {
            return Some(value.to_owned());
        }
        let value = self
            .args
            .get(self.next)
            .filter(|value| !value.starts_with('-'))?;
        self.next += 1;
        Some(value.clone())
    }

    pub(super) fn repeatable(&mut self) {
        self.repeatable = true;
    }

    pub(super) fn scope(&mut self, id: &str) {
        if self.explicit_task {
            self.scope = Some(id.to_owned());
        }
    }

    pub(super) fn scoped_value(&mut self) -> Result<String, String> {
        let value = self.value()?;
        if let Some((id, _)) = value.split_once('=') {
            self.scope(id);
        }
        Ok(value)
    }

    pub(super) fn alias(&mut self) -> Result<String, String> {
        let id = self.value()?;
        if self.explicit_task && id.is_empty() {
            return Err(format!("missing alias for {}", self.flag));
        }
        self.scope(&id);
        Ok(id)
    }

    pub(super) fn finish_option(&mut self) -> Result<(), String> {
        if !self.explicit_task {
            return Ok(());
        }
        if self.attached.is_some() {
            return Err(format!("{} does not take a value", self.flag));
        }
        let scope = self.scope.take();
        let flag = if self.flag == "-v" {
            "--verbose"
        } else {
            self.flag
        };
        if !std::mem::take(&mut self.repeatable) && !self.seen.insert((flag, scope.clone())) {
            return Err(match scope {
                Some(id) => format!("duplicate {flag} for alias '{id}'"),
                None => format!("duplicate {flag}"),
            });
        }
        Ok(())
    }
}
