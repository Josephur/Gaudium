//! The one contract of the commands that read options: which command a line names, and when
//! it asks for help.
//!
//! A command is chosen when its own parser reads its name as an option, never as the value of
//! another option. What stands before the name is thereby read with the arity its own parser
//! gives it, with no second list of options kept here, and a prompt that spells a command
//! stays a prompt. A parser only reads the line. What a value names is opened, created or set
//! up after [`Turn::begin`], which a line that asks for help never reaches.

use super::{options::DirectFront, usage};

#[derive(Clone, Copy)]
pub(super) enum Task {
    Run,
    Serve,
    Embed,
    Inspect,
}

impl Task {
    pub(super) fn parse(word: &str) -> Option<Self> {
        Some(match word {
            "run" => Self::Run,
            "serve" => Self::Serve,
            "embed" => Self::Embed,
            "inspect" => Self::Inspect,
            _ => return None,
        })
    }

    pub(super) fn selector(self) -> &'static str {
        match self {
            Self::Run => "--generate",
            Self::Serve => "--serve",
            Self::Embed => "--embed",
            Self::Inspect => "--inspect-model",
        }
    }
}

fn is_help(word: &str) -> bool {
    matches!(word, "--help" | "-h")
}

/// What takes effect once a command is known: the global options, told the command's name and
/// whether it is live.
type Setup<'a> = Box<dyn FnOnce(Option<&str>, bool) + 'a>;

/// Result of parsing options handed on to another command (such as `--vision-suite ... -- ...`).
pub(super) enum Forwarded {
    Help,
    Flags(Vec<String>),
}

/// The reading of a line by one command's parser after another.
pub(super) struct Turn<'a> {
    task: Option<Task>,
    names: &'static [&'static str],
    named: Option<&'static str>,
    help: bool,
    /// A parser read the whole line and a request for help in it, and its name nowhere.
    asked: bool,
    /// The parser of this turn read the line to its end, and its name nowhere.
    ended: bool,
    /// The parser reads forwarded options that a complete command can supplement.
    part: bool,
    /// The parser validates a complete command line up to [`Turn::stop_if_validating`]
    /// without printing help, running global setup, or reading input files.
    validate_only: bool,
    /// Option flags read by the parser during a [`Turn::forwarded_flags`] or
    /// [`Turn::validate_complete`] pass.
    forwarded_flags: Vec<String>,
    front: DirectFront,
    setup: Option<Setup<'a>>,
}

impl<'a> Turn<'a> {
    pub(super) fn new(
        task: Option<Task>,
        front: DirectFront,
        setup: impl FnOnce(Option<&str>, bool) + 'a,
    ) -> Self {
        Self {
            task,
            names: &[],
            named: None,
            help: false,
            asked: false,
            ended: false,
            part: false,
            validate_only: false,
            forwarded_flags: Vec::new(),
            front,
            setup: Some(Box::new(setup)),
        }
    }

    /// Lets `parser` read the line as the command of `names`. `None`: it read none of them as
    /// an option, so the line is not its command, and it has done nothing.
    pub(super) fn offer<T>(
        &mut self,
        names: &'static [&'static str],
        parser: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Option<Result<T, String>> {
        if self.task.is_some_and(|task| !names.contains(&task.selector())) {
            return None;
        }
        (self.names, self.named, self.help, self.ended) = (names, None, false, false);
        let result = parser(self);
        self.named.map(|_| result)
    }

    /// For a parser at every option `args[i]`, never at a value. `true`: the command is asked
    /// for help and the usage is printed, so the parser returns at once.
    pub(super) fn reads(&mut self, args: &[String], i: usize) -> bool {
        let word = args[i].as_str();
        if is_help(word) {
            self.help = true;
        } else if let Some(name) = self.names.iter().find(|name| **name == word) {
            self.named.get_or_insert(*name);
            // (a name that takes a value has none of this spelling: `--make-cert --help`)
            self.help |= args.get(i + 1).is_some_and(|next| is_help(next));
        }
        if let Some(name) = self.named.filter(|_| self.help) {
            if !self.validate_only {
                usage::command_help(name)();
            }
            return true;
        }
        false
    }

    pub(super) fn explicit_task(&self) -> bool {
        self.task.is_some()
    }

    /// The global options as they were read, before any of them takes effect.
    pub(super) fn front(&self) -> &DirectFront {
        &self.front
    }

    pub(super) fn part(&self) -> bool {
        self.part
    }

    pub(super) fn validating(&self) -> bool {
        self.validate_only
    }

    /// For a parser after its last option: the command's name, with nothing set up. An error
    /// when the line is another command's.
    pub(super) fn command(&mut self) -> Result<&'static str, String> {
        self.command_with_flags(&[])
    }

    pub(super) fn command_with_flags(&mut self, flags: &[&str]) -> Result<&'static str, String> {
        self.named.ok_or_else(|| {
            if self.part {
                self.forwarded_flags = flags.iter().map(|s| (*s).to_string()).collect();
            }
            self.ended = true;
            self.asked |= self.help;
            "the arguments do not name this command".into()
        })
    }

    /// Stops a [`Turn::validate_complete`] pass after every static command-line check has
    /// succeeded, before global front checks, global setup, or file reads.
    pub(super) fn stop_if_validating(&mut self, flags: &[&str]) -> Result<(), String> {
        if self.validate_only {
            self.forwarded_flags = flags.iter().map(|s| (*s).to_string()).collect();
            self.ended = true;
            return Err("complete command validated".into());
        }
        Ok(())
    }

    /// The same, and the global options take effect: from here the command may read, write and
    /// set up.
    pub(super) fn begin(&mut self) -> Result<(), String> {
        self.begin_as(true)
    }

    /// [`Self::begin`] for a command that can also run offline (the mock engine): `live` is
    /// false where it opens no Direct owner.
    pub(super) fn begin_as(&mut self, live: bool) -> Result<(), String> {
        let name = self.command()?;
        self.set_up(Some(name), live);
        Ok(())
    }

    /// Reads the options another command hands on to `parser`'s command, which stand without
    /// its name, before that command starts anything. Returns [`Forwarded::Help`] when help
    /// was requested (printing usage), or [`Forwarded::Flags`] with the exact flags read by
    /// the parser (never their values).
    pub(super) fn forwarded_flags<T>(
        parser: impl FnOnce(&mut Turn) -> Result<T, String>,
    ) -> Result<Forwarded, String> {
        let mut turn = Turn {
            task: None,
            names: &[],
            named: None,
            help: false,
            asked: false,
            ended: false,
            part: true,
            validate_only: false,
            forwarded_flags: Vec::new(),
            front: DirectFront::default(),
            setup: None,
        };
        // (without a name the parser stops at `begin`, at the latest)
        let result = parser(&mut turn);
        if turn.help {
            // (read as an option before anything the parser refused, as in a line of its own)
            usage::print_operator_reference();
            return Ok(Forwarded::Help);
        }
        match result {
            Err(refused) if !turn.ended => Err(refused),
            _ => Ok(Forwarded::Flags(turn.forwarded_flags)),
        }
    }

    /// Validates a complete command line (including its command name, such as `--generate ...`)
    /// through `parser` up to [`Turn::stop_if_validating`] without printing help, running global
    /// setup, or reading input files.
    pub(super) fn validate_complete<T>(
        names: &'static [&'static str],
        parser: impl FnOnce(&mut Turn) -> Result<T, String>,
    ) -> Result<Vec<String>, String> {
        let mut turn = Turn {
            task: None,
            names,
            named: None,
            help: false,
            asked: false,
            ended: false,
            part: false,
            validate_only: true,
            forwarded_flags: Vec::new(),
            front: DirectFront::default(),
            setup: None,
        };
        let result = parser(&mut turn);
        if turn.help {
            return Err("assembled command must not contain --help or -h".into());
        }
        match result {
            Err(refused) if !turn.ended => Err(refused),
            _ => Ok(turn.forwarded_flags),
        }
    }

    /// Reads the options another command hands on to `parser`'s command, which stand without
    /// its name, before that command starts anything. `Ok(true)`: a request for help is among
    /// them and the usage is printed. An error: the parser refuses them, as it would in every
    /// run they are handed to.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn forwarded<T>(parser: impl FnOnce(&mut Turn) -> Result<T, String>) -> Result<bool, String> {
        Ok(matches!(Self::forwarded_flags(parser)?, Forwarded::Help))
    }

    /// Whether a line no parser took asks for help: in its first word, which is no value, in
    /// an option of a parser that read all of it, or behind a command that reads by place
    /// (`placed`). A value of an option no parser could place is never looked at.
    pub(super) fn asked_without_a_parser(&self, args: &[String], placed: bool) -> bool {
        args.get(1).is_some_and(|word| is_help(word)) || self.asked || (placed && help_by_place(args))
    }

    /// What [`Self::begin`] does for a command that reads its arguments by place: `word` is the
    /// first one.
    pub(super) fn begin_by_place(&mut self, word: Option<&str>) {
        self.set_up(word, true);
    }

    fn set_up(&mut self, word: Option<&str>, live: bool) {
        // (one command begins in a process; a second one finds the options in effect)
        if let Some(setup) = self.setup.take() {
            setup(word, live);
        }
    }
}

/// Whether a command that reads its arguments by place is asked for help. None of them has
/// this spelling but the text of `--tokenize <dir> <text>`, which is its second argument
/// however many follow it.
pub(super) fn help_by_place(args: &[String]) -> bool {
    let text = args.get(1).is_some_and(|word| word == "--tokenize").then_some(3);
    args.iter().enumerate().skip(1).any(|(i, word)| is_help(word) && Some(i) != text)
}
