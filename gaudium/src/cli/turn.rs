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

/// What takes effect once a command is known: the global options, told the command's name.
type Setup<'a> = Box<dyn FnOnce(Option<&str>, &[&str], bool) + 'a>;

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
    /// Option flags read by the parser during a [`Turn::forwarded_flags`] pass.
    forwarded_flags: Vec<String>,
    front: DirectFront,
    setup: Option<Setup<'a>>,
}

impl<'a> Turn<'a> {
    pub(super) fn new(
        task: Option<Task>,
        front: DirectFront,
        setup: impl FnOnce(Option<&str>, &[&str], bool) + 'a,
    ) -> Self {
        Self {
            task,
            names: &[],
            named: None,
            help: false,
            asked: false,
            ended: false,
            part: false,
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
            usage::command_help(name)();
            return true;
        }
        false
    }

    pub(super) fn explicit_task(&self) -> bool {
        self.task.is_some()
    }

    /// Check whether the parsed global options are suitable for standalone Direct.
    pub(super) fn allows_direct_front(&self, flags: &[&str]) -> bool {
        self.front.allows(flags)
    }

    pub(super) fn part(&self) -> bool {
        self.part
    }

    /// For a parser after its last option: the global options take effect, and from here the
    /// command may read, write and set up. An error when the line is another command's.
    pub(super) fn begin(&mut self) -> Result<bool, String> {
        self.begin_with_flags(&[])
    }

    pub(super) fn begin_with_flags(&mut self, flags: &[&str]) -> Result<bool, String> {
        let Some(name) = self.named else {
            if self.part {
                self.forwarded_flags = flags.iter().map(|s| (*s).to_string()).collect();
            }
            self.ended = true;
            self.asked |= self.help;
            return Err("the arguments do not name this command".into());
        };
        Ok(self.set_up(Some(name), flags))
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

    /// The same for a command that reads its arguments by place: `word` is the first one.
    pub(super) fn begin_by_place(&mut self, word: Option<&str>) -> bool {
        self.set_up(word, &[])
    }

    fn set_up(&mut self, mode: Option<&str>, flags: &[&str]) -> bool {
        // (one command begins in a process; a second one finds the options in effect)
        self.setup.take().is_some_and(|setup| {
            let direct_front = self.allows_direct_front(flags);
            setup(mode, flags, direct_front);
            direct_front
        })
    }
}

/// Whether a command that reads its arguments by place is asked for help. None of them has
/// this spelling but the text of `--tokenize <dir> <text>`, which is its second argument
/// however many follow it.
pub(super) fn help_by_place(args: &[String]) -> bool {
    let text = args.get(1).is_some_and(|word| word == "--tokenize").then_some(3);
    args.iter().enumerate().skip(1).any(|(i, word)| is_help(word) && Some(i) != text)
}
