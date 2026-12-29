//! The one contract of the commands that read options: which command a line names, and when
//! it asks for help.
//!
//! A command is chosen when its own parser reads its name as an option, never as the value of
//! another option. What stands before the name is thereby read with the arity its own parser
//! gives it, with no second list of options kept here, and a prompt that spells a command
//! stays a prompt. A parser only reads the line. What a value names is opened, created or set
//! up after [`Turn::begin`], which a line that asks for help never reaches.

use super::usage::print_usage;

fn is_help(word: &str) -> bool {
    matches!(word, "--help" | "-h")
}

/// What takes effect once a command is known: the global options, told the command's name.
type Setup<'a> = Box<dyn FnOnce(Option<&str>) -> bool + 'a>;

/// The reading of a line by one command's parser after another.
pub(super) struct Turn<'a> {
    names: &'static [&'static str],
    named: Option<&'static str>,
    help: bool,
    setup: Option<Setup<'a>>,
}

impl<'a> Turn<'a> {
    pub(super) fn new(setup: impl FnOnce(Option<&str>) -> bool + 'a) -> Self {
        Self { names: &[], named: None, help: false, setup: Some(Box::new(setup)) }
    }

    /// Lets `parser` read the line as the command of `names`. `None`: it read none of them as
    /// an option, so the line is not its command, and it has done nothing.
    pub(super) fn offer<T>(
        &mut self,
        names: &'static [&'static str],
        parser: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Option<Result<T, String>> {
        (self.names, self.named, self.help) = (names, None, false);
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
        let asked = self.named.is_some() && self.help;
        if asked {
            print_usage();
        }
        asked
    }

    /// For a parser after its last option: the global options take effect, and from here the
    /// command may read, write and set up. An error when the line is another command's.
    pub(super) fn begin(&mut self) -> Result<bool, String> {
        let name = self.named.ok_or("the arguments do not name this command")?;
        Ok(self.set_up(Some(name)))
    }

    /// The same for a command that reads its arguments by place: `word` is the first one.
    pub(super) fn begin_by_place(&mut self, word: Option<&str>) -> bool {
        self.set_up(word)
    }

    fn set_up(&mut self, mode: Option<&str>) -> bool {
        // (one command begins in a process; a second one finds the options in effect)
        self.setup.take().is_some_and(|setup| setup(mode))
    }
}

/// Whether a line no parser took asks for help. Its first word is the command and reads the
/// rest by place, where none of them has this spelling but the text of `--tokenize <dir> <text>`.
pub(super) fn help_by_place(args: &[String]) -> bool {
    let text = (args.len() == 4 && args[1] == "--tokenize").then_some(3);
    args.iter().enumerate().skip(1).any(|(i, word)| is_help(word) && Some(i) != text)
}
