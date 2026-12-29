//! Dependency checks over the checked-in Rust and OpenRattle module trees.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Text(String),
    Sep,
    Punct(char),
}

/// The tokens of Rust source with their lines: comments dropped, string contents kept apart from the code.
fn tokens(src: &str) -> Vec<(Tok, usize)> {
    let (b, mut out, mut i, mut line) = (src.as_bytes(), Vec::new(), 0, 1);
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let text = |from: usize, to: usize| String::from_utf8_lossy(&b[from..to]).into_owned();
    while i < b.len() {
        let (c, rest) = (b[i], &b[i..]);
        if c == b'\n' {
            line += 1;
            i += 1;
        } else if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let mut depth = 1;
            i += 2;
            while depth > 0 && i < b.len() {
                if b[i..].starts_with(b"/*") {
                    (depth, i) = (depth + 1, i + 2);
                } else if b[i..].starts_with(b"*/") {
                    (depth, i) = (depth - 1, i + 2);
                } else {
                    line += usize::from(b[i] == b'\n');
                    i += 1;
                }
            }
        } else if c == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            let j = j.min(b.len());
            out.push((Tok::Text(text(i + 1, j)), line));
            line += b[i..j].iter().filter(|&&c| c == b'\n').count();
            i = j + 1;
        } else if c == b'r' && (i == 0 || !word(b[i - 1])) && rest[1..].iter().find(|&&c| c != b'#') == Some(&b'"') {
            // a raw string: r"..", r#".."#
            let hashes = rest[1..].iter().take_while(|&&c| c == b'#').count();
            let (start, close) = (i + 2 + hashes, [&b"\""[..], &b"#".repeat(hashes)].concat());
            let j = (start..b.len()).find(|&j| b[j..].starts_with(&close)).unwrap_or(b.len());
            out.push((Tok::Text(text(start, j)), line));
            line += b[i..j].iter().filter(|&&c| c == b'\n').count();
            i = j + close.len();
        } else if rest.starts_with(b"r#") && rest.get(2).is_some_and(|&c| word(c)) {
            // Raw identifiers have the same module name as an ordinary identifier.
            i += 2;
        } else if c == b'\'' {
            // a character (`'x'`, `'\n'`, `'\u{..}'`) or the tick of a lifetime
            let len = if rest.get(1) == Some(&b'\\') {
                rest[2..].iter().position(|&c| c == b'\'').map(|n| n + 2)
            } else {
                // one character of 1 to 4 bytes, then the closing tick
                (2..=5).find(|&n| rest.get(n) == Some(&b'\'') && std::str::from_utf8(&rest[1..n]).is_ok_and(|s| s.chars().count() == 1))
            };
            i += 1 + len.unwrap_or(0);
        } else if word(c) {
            let end = i + rest.iter().position(|&c| !word(c)).unwrap_or(rest.len());
            out.push((Tok::Word(text(i, end)), line));
            i = end;
        } else if rest.starts_with(b"::") {
            out.push((Tok::Sep, line));
            i += 2;
        } else {
            if c.is_ascii_punctuation() {
                out.push((Tok::Punct(c as char), line));
            }
            i += 1;
        }
    }
    out
}

type Module = Vec<String>;
type Scope = Vec<usize>;

fn segments(path: &str) -> Module {
    path.split("::").map(str::to_owned).collect()
}

fn starts(path: &[String], prefix: &str) -> bool {
    let mut actual = path.iter().map(String::as_str);
    prefix.split("::").all(|part| actual.next() == Some(part))
}

#[derive(Clone, Debug)]
struct Import {
    path: Module,
    name: String,
}

/// Read the leaves of a use tree, including the name each leaf introduces.
fn use_tree(t: &[(Tok, usize)], i: &mut usize, prefix: &[String], out: &mut Vec<Import>) {
    let mut path = prefix.to_vec();
    if t.get(*i).is_some_and(|x| x.0 == Tok::Sep) {
        *i += 1;
    }
    while let Some((Tok::Word(word), _)) = t.get(*i) {
        path.push(word.clone());
        *i += 1;
        if !t.get(*i).is_some_and(|x| x.0 == Tok::Sep) {
            break;
        }
        *i += 1;
    }

    if t.get(*i).is_some_and(|x| x.0 == Tok::Punct('{')) {
        *i += 1;
        while !t.get(*i).is_some_and(|x| x.0 == Tok::Punct('}')) {
            use_tree(t, i, &path, out);
            if !t.get(*i).is_some_and(|x| x.0 == Tok::Punct(',')) {
                // A closing brace ends the group. Stop on unrecognized tokens too.
                break;
            }
            *i += 1;
        }
        *i += usize::from(t.get(*i).is_some_and(|x| x.0 == Tok::Punct('}')));
        return;
    }

    let Some(last) = path.last() else { return };
    let mut name = last.clone();
    if last == "self" && path.len() > prefix.len() && !prefix.is_empty() {
        path.pop();
        name = path.last().unwrap().clone();
    }
    if t.get(*i).is_some_and(|x| x.0 == Tok::Punct('*')) {
        name = "*".to_owned();
        *i += 1;
    } else if let [(Tok::Word(as_word), _), (Tok::Word(alias), _), ..] = &t[*i..] {
        if as_word == "as" {
            name = alias.clone();
            *i += 2;
        }
    }
    if !path.is_empty() {
        out.push(Import { path, name });
    }
}

#[derive(Clone, Debug)]
struct Site {
    file: String,
    module: Module,
    line: usize,
}

impl Site {
    fn diagnostic(&self, target: &str, rule: &str) -> String {
        format!(
            "{}:{} [{}] -> {target}: {rule}",
            self.file,
            self.line,
            self.module.join("::")
        )
    }
}

struct Reference {
    site: Site,
    scope: Scope,
    features: Features,
    path: Module,
    // Only import declarations introduce a name. In-place paths never qualify for a re-export exception.
    import: Option<(String, bool)>,
}

/// Keep only feature requirements that follow from an attribute. Unknown predicates
/// leave the edge possible, so a source change cannot hide a forbidden import.
#[derive(Clone, Default, PartialEq, Eq)]
struct Features {
    required: BTreeMap<String, bool>,
    conflict: bool,
}

impl Features {
    fn require(&mut self, name: String, enabled: bool) {
        self.conflict |= self
            .required
            .insert(name, enabled)
            .is_some_and(|old| old != enabled);
    }

    fn and(&self, other: &Self) -> Self {
        let mut result = self.clone();
        result.conflict |= other.conflict;
        for (name, &enabled) in &other.required {
            result.require(name.clone(), enabled);
        }
        result
    }
}

fn meta_args(tokens: &[(Tok, usize)]) -> impl Iterator<Item = &[(Tok, usize)]> {
    let mut depth = 0;
    tokens
        .split(move |(token, _)| match token {
            Tok::Punct('(' | '[' | '{') => {
                depth += 1;
                false
            }
            Tok::Punct(')' | ']' | '}') => {
                depth -= 1;
                false
            }
            Tok::Punct(',') => depth == 0,
            _ => false,
        })
        .filter(|arg| !arg.is_empty())
}

/// Return whether this predicate is exactly the conjunction we recorded.
fn cfg_features(tokens: &[(Tok, usize)], enabled: bool, out: &mut Features) -> bool {
    match tokens {
        [(Tok::Word(key), _), (Tok::Punct('='), _), (Tok::Text(name), _)] if key == "feature" => {
            out.require(name.clone(), enabled);
            true
        }
        [(Tok::Word(name), _), (Tok::Punct('('), _), args @ .., (Tok::Punct(')'), _)]
            if name == "not" =>
        {
            let mut args = meta_args(args);
            let (Some(arg), None) = (args.next(), args.next()) else {
                return false;
            };
            cfg_features(arg, !enabled, out)
        }
        [(Tok::Word(name), _), (Tok::Punct('('), _), args @ .., (Tok::Punct(')'), _)]
            if (name == "all" && enabled) || (name == "any" && !enabled) =>
        {
            let mut exact = true;
            for arg in meta_args(args) {
                exact &= cfg_features(arg, enabled, out);
            }
            exact
        }
        _ => false,
    }
}

#[derive(Default)]
struct ModulePaths {
    fixed: Option<String>,
    conditional: Vec<(String, Features)>,
    default_features: Features,
}

impl ModulePaths {
    fn read_attr(&mut self, attr: &[(Tok, usize)], predicate: Option<(&Features, bool)>) {
        match attr {
            [(Tok::Word(name), _), (Tok::Punct('='), _), (Tok::Text(path), _)]
                if name == "path" =>
            {
                if let Some((features, exact)) = predicate {
                    self.conditional.push((path.clone(), features.clone()));
                    // The complement of a single exact requirement is another requirement.
                    if exact && !features.conflict && features.required.len() == 1 {
                        let (name, enabled) = features.required.first_key_value().unwrap();
                        self.default_features.require(name.clone(), !enabled);
                    }
                } else {
                    self.fixed = Some(path.clone());
                }
            }
            [(Tok::Word(name), _), (Tok::Punct('('), _), args @ .., (Tok::Punct(')'), _)]
                if name == "cfg_attr" =>
            {
                let mut args = meta_args(args);
                if let Some(condition) = args.next() {
                    let (mut features, inherited_exact) = predicate
                        .map(|(features, exact)| (features.clone(), exact))
                        .unwrap_or((Features::default(), true));
                    let exact = cfg_features(condition, true, &mut features) && inherited_exact;
                    for attr in args {
                        self.read_attr(attr, Some((&features, exact)));
                    }
                }
            }
            _ => {}
        }
    }

    fn overrides<'a>(&'a self, base: &Features) -> impl Iterator<Item = (&'a str, Features)> + 'a {
        let base = base.clone();
        self.fixed
            .iter()
            .map(|path| (path.as_str(), Features::default()))
            .chain(
                self.conditional
                    .iter()
                    .map(|(path, gate)| (path.as_str(), gate.clone())),
            )
            .map(move |(path, gate)| (path, base.and(&gate)))
            .filter(|(_, gate)| !gate.conflict)
    }
}

struct ModuleSource {
    module: Module,
    explicit: Vec<(String, Features)>,
    defaults: Vec<String>,
    features: Features,
}

struct InlineModule {
    depth: usize,
    features: Features,
    directories: Vec<(PathBuf, Features)>,
}

fn function_body(signature: &[(Tok, usize)]) -> Option<usize> {
    let mut groups = 0;
    let mut generics = 0;
    for (i, (token, _)) in signature.iter().enumerate() {
        match token {
            Tok::Punct('{') if groups == 0 && generics == 0 => return Some(i),
            Tok::Punct(';') if groups == 0 && generics == 0 => return None,
            Tok::Punct('(' | '[' | '{') => groups += 1,
            Tok::Punct(')' | ']' | '}') => groups -= 1,
            Tok::Punct('<') if groups == 0 => generics += 1,
            Tok::Punct('>')
                if groups == 0
                    && generics > 0
                    && !(i > 0 && signature[i - 1].0 == Tok::Punct('-')) =>
            {
                generics -= 1;
            }
            _ => {}
        }
    }
    None
}

#[derive(Default)]
struct Tree {
    modules: BTreeSet<Module>,
    references: Vec<Reference>,
    imports: BTreeMap<(Module, Scope, String), Vec<usize>>,
    overrides: Vec<(Site, Module, String, Features)>,
    override_targets: BTreeMap<Module, Vec<(Module, Features)>>,
    exports: Vec<(Site, String)>,
    bindings: Vec<(Site, String)>,
}

impl Tree {
    fn visit(
        &mut self,
        file: &str,
        module: Module,
        src: &str,
        overridden: bool,
        module_features: Features,
    ) -> Vec<ModuleSource> {
        self.modules.insert(module.clone());
        let file_path = Path::new(file);
        let here = file_path.parent().unwrap();
        let stem = file_path.file_stem().unwrap().to_str().unwrap();
        let below = if overridden || ["lib", "mod"].contains(&stem) {
            here.to_path_buf()
        } else {
            here.join(stem)
        };
        let suffix = file_path.extension().unwrap().to_str().unwrap();
        let t = tokens(src);
        let mut children = Vec::new();
        let mut at = module.clone();
        let mut braces = Scope::new();
        let mut inline = Vec::<InlineModule>::new();
        let mut functions = Vec::<(usize, Features)>::new();
        let mut body_features = BTreeMap::new();
        let mut foreign = None;
        let mut paths = ModulePaths::default();
        let mut item_features = Features::default();
        let mut link_name = None;
        let mut public = false;
        let mut i = 0;

        while i < t.len() {
            let is = |k: usize, w: &str| matches!(t.get(k), Some((Tok::Word(x), _)) if x == w);
            let punct = |k: usize, c| t.get(k).is_some_and(|x| x.0 == Tok::Punct(c));
            let scope = || braces[inline.last().map_or(0, |frame| frame.depth + 1)..].to_vec();
            let inherited = inline
                .last()
                .map_or(&module_features, |frame| &frame.features);
            let item_gate = |parent: &Features| {
                let gate = parent.and(&item_features);
                if let Some((_, outer)) = functions.last() {
                    gate.and(outer)
                } else {
                    gate
                }
            };
            let features = || item_gate(inherited);
            let site = || Site {
                file: file.to_owned(),
                module: at.clone(),
                line: t[i].1,
            };
            match &t[i].0 {
                Tok::Punct('{') => {
                    if let Some(gate) = body_features.remove(&i) {
                        functions.push((braces.len(), gate));
                    }
                    braces.push(i);
                }
                Tok::Punct('}') => {
                    braces.pop();
                    if functions
                        .last()
                        .is_some_and(|(depth, _)| *depth == braces.len())
                    {
                        functions.pop();
                    }
                    if inline
                        .last()
                        .is_some_and(|frame| frame.depth == braces.len())
                    {
                        inline.pop();
                        at.pop();
                    }
                    if foreign == Some(braces.len()) {
                        foreign = None;
                    }
                }
                Tok::Punct('#')
                    if punct(i + 1, '[') || (punct(i + 1, '!') && punct(i + 2, '[')) =>
                {
                    let inner = punct(i + 1, '!');
                    if !inner && is(i + 2, "link_name") {
                        if let Some((Tok::Text(value), _)) = t.get(i + 4) {
                            link_name = Some(value.clone());
                        }
                    }
                    // Attributes can contain bracketed arrays. Skip the complete attribute.
                    let mut depth = 1;
                    i += if inner { 3 } else { 2 };
                    let start = i;
                    while i < t.len() && depth > 0 {
                        depth += usize::from(punct(i, '['));
                        depth -= usize::from(punct(i, ']'));
                        i += 1;
                    }
                    if !inner && depth == 0 {
                        let attr = &t[start..i - 1];
                        if let [(Tok::Word(name), _), (Tok::Punct('('), _), args @ .., (Tok::Punct(')'), _)] =
                            attr
                        {
                            if name == "cfg" {
                                cfg_features(args, true, &mut item_features);
                            }
                        }
                        paths.read_attr(attr, None);
                    }
                    continue;
                }
                Tok::Word(w) if w == "pub" => {
                    public = true;
                    if punct(i + 1, '(') {
                        i += 2;
                        while i < t.len() && !punct(i, ')') {
                            i += 1;
                        }
                    }
                    i += 1;
                    continue;
                }
                Tok::Word(w) if w == "mod" => {
                    if let Some((Tok::Word(child), _)) = t.get(i + 1) {
                        let mut name = at.clone();
                        name.push(child.clone());
                        let root = [(below.clone(), module_features.clone())];
                        let directories = inline
                            .last()
                            .map_or(root.as_slice(), |frame| &frame.directories);
                        if punct(i + 2, '{') {
                            self.modules.insert(name.clone());
                            let mut variants = Vec::new();
                            for (dir, gate) in directories {
                                let gate = item_gate(gate);
                                if paths.fixed.is_none() {
                                    variants
                                        .push((dir.join(child), gate.and(&paths.default_features)));
                                }
                                let base = if inline.is_empty() { here } else { dir };
                                for (path, gate) in paths.overrides(&gate) {
                                    let path = portable_path(&base.join(path));
                                    self.overrides.push((
                                        site(),
                                        name.clone(),
                                        path.clone(),
                                        gate.clone(),
                                    ));
                                    variants.push((PathBuf::from(path), gate));
                                }
                            }
                            inline.push(InlineModule {
                                depth: braces.len(),
                                features: features(),
                                directories: variants,
                            });
                            at = name;
                        } else if punct(i + 2, ';') {
                            for (nested, gate) in directories {
                                let gate = item_gate(gate);
                                if gate.conflict {
                                    continue;
                                }
                                let dir = if inline.is_empty() { here } else { nested };
                                let defaults = if paths.fixed.is_none() {
                                    let mut files = vec![
                                        portable_path(&nested.join(format!("{child}.{suffix}"))),
                                        portable_path(
                                            &nested.join(child).join(format!("mod.{suffix}")),
                                        ),
                                    ];
                                    if suffix == "rt" {
                                        files.push(portable_path(
                                            &nested.join(format!("{child}.rs")),
                                        ));
                                    }
                                    files
                                } else {
                                    Vec::new()
                                };
                                let explicit: Vec<_> = paths
                                    .overrides(&gate)
                                    .map(|(path, gate)| (portable_path(&dir.join(path)), gate))
                                    .collect();
                                for (file, gate) in &explicit {
                                    self.overrides.push((
                                        site(),
                                        name.clone(),
                                        file.clone(),
                                        gate.clone(),
                                    ));
                                }
                                children.push(ModuleSource {
                                    module: name.clone(),
                                    explicit,
                                    defaults,
                                    features: gate.and(&paths.default_features),
                                });
                            }
                        }
                    }
                }
                Tok::Word(w) if w == "use" || (w == "extern" && is(i + 1, "crate")) => {
                    let mut end = i + if w == "use" { 1 } else { 2 };
                    let mut imports = Vec::new();
                    use_tree(&t, &mut end, &[], &mut imports);
                    for Import { path, name } in imports {
                        if name != "_" {
                            self.imports
                                .entry((at.clone(), scope(), name.clone()))
                                .or_default()
                                .push(self.references.len());
                        }
                        self.references.push(Reference {
                            site: site(),
                            scope: scope(),
                            features: features(),
                            path,
                            import: Some((name, public)),
                        });
                    }
                    i = end;
                    paths = ModulePaths::default();
                    item_features = Features::default();
                    public = false;
                    continue;
                }
                Tok::Word(w)
                    if w == "extern"
                        && matches!(t.get(i + 1), Some((Tok::Text(abi), _)) if abi == "C") =>
                {
                    if punct(i + 2, '{') {
                        foreign = Some(braces.len());
                    } else if is(i + 2, "fn") {
                        if let Some((Tok::Word(name), _)) = t.get(i + 3) {
                            if public && name.starts_with("gr_") {
                                self.exports.push((site(), name.clone()));
                            }
                        }
                    }
                }
                Tok::Word(w) if w == "fn" && foreign.is_some_and(|d| d + 1 == braces.len()) => {
                    if let Some((Tok::Word(name), _)) = t.get(i + 1) {
                        self.bindings
                            .push((site(), link_name.take().unwrap_or_else(|| name.clone())));
                    }
                }
                Tok::Word(w)
                    if w == "fn"
                        && item_features != Features::default()
                        && matches!(t.get(i + 1), Some((Tok::Word(_), _))) =>
                {
                    if let Some(body) = function_body(&t[i + 2..]) {
                        body_features.insert(i + 2 + body, features());
                    }
                }
                Tok::Word(w) if t.get(i + 1).is_some_and(|x| x.0 == Tok::Sep) => {
                    let mut path = vec![w.clone()];
                    let mut end = i;
                    while let (Some((Tok::Sep, _)), Some((Tok::Word(part), _))) =
                        (t.get(end + 1), t.get(end + 2))
                    {
                        path.push(part.clone());
                        end += 2;
                    }
                    if path.len() > 1 {
                        self.references.push(Reference {
                            site: site(),
                            scope: scope(),
                            features: features(),
                            path,
                            import: None,
                        });
                        i = end;
                    }
                }
                _ => {}
            }
            paths = ModulePaths::default();
            // A function's outer attributes precede qualifiers such as `async unsafe fn`.
            if !matches!(&t[i].0, Tok::Word(w) if ["async", "const", "unsafe", "extern", "default"].contains(&w.as_str()))
                && !(matches!(&t[i].0, Tok::Text(_)) && i > 0 && is(i - 1, "extern"))
            {
                item_features = Features::default();
            }
            public = false;
            i += 1;
        }
        children
    }

    fn walk(root: &str, read: impl Fn(&str) -> Option<String>) -> Self {
        let mut tree = Self::default();
        let mut pending = VecDeque::from([ModuleSource {
            module: Vec::new(),
            explicit: Vec::new(),
            defaults: vec![root.to_owned()],
            features: Features::default(),
        }]);
        while let Some(ModuleSource {
            module,
            explicit,
            defaults,
            features,
        }) = pending.pop_front()
        {
            // Read all literal overrides and the default if it exists. A module gated by
            // the same predicate as its path override may have no default source at all.
            let default = (!features.conflict)
                .then(|| defaults.iter().find_map(|f| read(f).map(|s| (f, s))))
                .flatten();
            assert!(
                features.conflict || !explicit.is_empty() || default.is_some(),
                "module {} has no source at {defaults:?}",
                module.join("::")
            );
            if let Some((file, src)) = default {
                pending.extend(tree.visit(file, module.clone(), &src, false, features));
            }
            for (file, features) in explicit {
                let src = read(&file).unwrap_or_else(|| {
                    panic!("module {} has no source at {file}", module.join("::"))
                });
                pending.extend(tree.visit(&file, module.clone(), &src, true, features));
            }
        }
        let source_dir = Path::new(root).parent().unwrap();
        for (_, declared, file, features) in &tree.overrides {
            if let Ok(relative) = Path::new(file).strip_prefix(source_dir) {
                let without_extension = relative.with_extension("");
                let natural = if without_extension.ends_with("mod") {
                    without_extension.parent().unwrap()
                } else {
                    &without_extension
                };
                let module = natural
                    .iter()
                    .map(|s| s.to_str().unwrap().to_owned())
                    .collect();
                tree.override_targets
                    .entry(declared.clone())
                    .or_default()
                    .push((module, features.clone()));
            }
        }
        tree
    }

    /// Resolve a reference and the intermediate paths it names. For example, a re-export of
    /// a generic type from a sibling still crosses that sibling even if the type lives below it.
    fn targets(&self, source: usize) -> BTreeSet<Module> {
        let mut targets = BTreeSet::new();
        let mut pending = vec![(
            source,
            self.references[source].path.clone(),
            Vec::new(),
            Features::default(),
            0,
        )];
        while let Some((index, path, trail, features, glob_tail)) = pending.pop() {
            if trail.contains(&index) {
                continue;
            }
            let r = &self.references[index];
            let features = features.and(&r.features);
            if features.conflict {
                continue;
            }
            let mut trail = trail;
            trail.push(index);
            let at = &r.site.module;
            let target = match path.first().map(String::as_str) {
                Some("crate") => path[1..].to_vec(),
                Some("self") => [at.as_slice(), &path[1..]].concat(),
                Some("super") => {
                    let ups = path.iter().take_while(|s| *s == "super").count();
                    let Some(depth) = at.len().checked_sub(ups) else {
                        continue;
                    };
                    [&at[..depth], &path[ups..]].concat()
                }
                Some(head) => {
                    let local = |id: &usize| {
                        let candidate = &self.references[*id];
                        candidate.site.file == r.site.file
                            && !trail.contains(id)
                            && !features.and(&candidate.features).conflict
                    };
                    let binding = (0..=r.scope.len()).rev().find_map(|depth| {
                        self.imports
                            .get(&(at.clone(), r.scope[..depth].to_vec(), head.to_owned()))
                            .filter(|ids| ids.iter().any(local))
                    });
                    if let Some(ids) = binding {
                        for &id in ids.iter().filter(|id| local(id)) {
                            pending.push((
                                id,
                                [&self.references[id].path, &path[1..]].concat(),
                                trail.clone(),
                                features.clone(),
                                glob_tail,
                            ));
                        }
                        continue;
                    }
                    let child = [at.as_slice(), &path[..1]].concat();
                    if self.modules.contains(&child) {
                        [at.as_slice(), &path].concat()
                    } else {
                        path
                    }
                }
                None => continue,
            };
            // A glob lookup appends a name before it knows where the namespace lives.
            // Only that namespace can be followed until it resolves to a scanned module.
            let namespace_end = target.len() - glob_tail;
            let glob_tail = if self.modules.contains(&target[..namespace_end]) {
                0
            } else {
                glob_tail
            };
            // A named alias replaces one component. A glob forwards the entire suffix
            // to the re-exported namespace, where a name or another glob can resolve it.
            for j in 0..target.len() - glob_tail {
                for (name, suffix, glob) in [
                    (target[j].as_str(), &target[j + 1..], false),
                    ("*", &target[j..], true),
                ] {
                    if let Some(ids) =
                        self.imports
                            .get(&(target[..j].to_vec(), Scope::new(), name.to_owned()))
                    {
                        for &id in ids {
                            let import = &self.references[id];
                            if !glob || import.import.as_ref().is_some_and(|(_, public)| *public) {
                                pending.push((
                                    id,
                                    [import.path.as_slice(), suffix].concat(),
                                    trail.clone(),
                                    features.clone(),
                                    if glob { suffix.len() } else { glob_tail },
                                ));
                            }
                        }
                    }
                }
            }
            if glob_tail != 0 {
                continue;
            }
            for j in 1..=target.len() {
                if let Some(origins) = self.override_targets.get(&target[..j]) {
                    for (origin, gate) in origins {
                        if !features.and(gate).conflict {
                            targets.insert([origin.as_slice(), &target[j..]].concat());
                        }
                    }
                }
            }
            targets.insert(target);
        }
        targets
    }
}

fn portable_path(path: &Path) -> String {
    use std::path::Component;
    let mut clean = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => {
                assert!(clean.pop(), "module path leaves source tree: {path:?}")
            }
            Component::CurDir => {}
            _ => clean.push(part),
        }
    }
    clean.to_str().unwrap().to_owned()
}

const FAMILIES: &[&str] = &[
    "qwen3",
    "qwen4",
    "qwen_image",
    "gemma4",
    "muse_glimmer",
    "inkling2",
    "nemochonk",
];

fn family(path: &[String]) -> Option<&'static str> {
    if !starts(path, "engine") {
        return None;
    }
    let top = path.get(1)?;
    FAMILIES
        .iter()
        .copied()
        .find(|f| top == f || top.strip_prefix(f).is_some_and(|s| s.starts_with('_')))
}

fn has_prefix(path: &[String], prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| starts(path, p))
}

fn device(path: &[String]) -> bool {
    has_prefix(path, &[
        "gaudium_card", "g2cf_exec::runtime", "g2cf_exec::scal", "g2cf_exec::pdma",
        "g2cf_exec::dmabuf", "g2cf_exec::dec", "g2cf_exec::firmware",
        "engine::direct_owner", "engine::direct_load", "engine::direct_worker",
        "engine::direct_batch_worker", "engine::qwen_image::direct", "engine::qwen_image::direct_flow",
    ]) || (family(path).is_some() && path.iter().skip(2).any(|s| s == "device"))
        // A whole SDK import or glob makes its live API available under a new name.
        || path == ["g2cf_exec"]
}

fn planning(path: &[String]) -> bool {
    has_prefix(
        path,
        &[
            "engine::direct_graph",
            "engine::direct_abi",
            "engine::direct_windows",
            "engine::direct_order",
            "engine::direct_schedule",
            "engine::direct_plans",
            "engine::prefill_shapes",
            "engine::direct_vit::plan",
            "engine::qwen4::direct::planner",
            "engine::gemma4::direct::plan",
            "engine::inkling2::direct::plan",
            "engine::nemochonk::experts::direct_kernels::contracts",
            "engine::nemochonk::experts::direct_kernels::contracts_v2",
            "engine::nemochonk::experts::direct_kernels::contracts_wave",
            "engine::qwen_image::config",
            "engine::qwen_image::weights",
        ],
    )
}

/// These exact interfaces still cross a boundary today. A removed edge must remove its entry.
#[rustfmt::skip]
const LEGACY: &[(&str, &str, &[&str], &str)] = &[
    ("src/engine/direct_graph.rs", "engine::direct_graph", &["g2cf_exec::runtime::dag::DagBinder", "g2cf_exec::runtime::dag::DagSession", "g2cf_exec::runtime::dag::PreparedDag"], "move graph binding and preparation to the executor"),
    ("src/engine/direct_abi.rs", "engine::direct_abi", &["g2cf_exec::runtime::dag::DagBinder", "g2cf_exec::runtime::dag::DagSession", "g2cf_exec::runtime::dag::StagedKernel"], "move kernel staging out of ABI validation"),
    ("src/engine/direct_windows.rs", "engine::direct_windows", &["g2cf_exec::runtime::dag::DagSession", "g2cf_exec::runtime::dag::StagedKernel"], "move resident kernel staging to the executor"),
    ("src/engine/gemma4/direct/plan.rs", "engine::gemma4::direct::plan", &["engine::direct_owner::STOCK_RESERVE"], "pass the stock reserve into the planner"),
    ("src/engine/qwen4/direct/planner.rs", "engine::qwen4::direct::planner", &["gaudium_card::synapse::ffi::SynDataType", "gaudium_card::synapse::ffi::SynDataType::Bf16", "gaudium_card::synapse::ffi::SynDataType::Float", "gaudium_card::synapse::ffi::SynDataType::Fp8_143", "gaudium_card::synapse::graph::GraphBuilder", "gaudium_card::synapse::graph::NodeId", "gaudium_card::synapse::graph::NodeIoView", "gaudium_card::synapse::graph::TensorId", "gaudium_card::synapse::graph::TensorView"], "pass graph facts to the planner without Synapse types"),
    ("src/engine/qwen4/direct/planner/rows.rs", "engine::qwen4::direct::planner::rows", &["gaudium_card::synapse::graph::GraphBuilder", "gaudium_card::synapse::graph::GraphBuilder::new", "gaudium_card::synapse::graph::NodeIoView"], "pass row and layout facts without a Synapse graph"),
    ("src/engine/qwen4/direct/planner/attention.rs", "engine::qwen4::direct::planner::attention", &["gaudium_card::synapse::graph::NodeIoView"], "pass the attention view without a Synapse graph"),
    ("src/engine/qwen4/direct/planner/storage.rs", "engine::qwen4::direct::planner::storage", &["gaudium_card::synapse::graph::GraphBuilder"], "pass storage facts without a Synapse graph"),
    ("src/engine/gemma4/direct/plan.rs", "engine::gemma4::direct::plan::tests", &["gaudium_card::synapse::recipe_cache::sha256_hex"], "use a host hash for plan fixtures"),
    ("src/engine/inkling2/direct/plan.rs", "engine::inkling2::direct::plan", &["engine::direct_owner", "engine::direct_owner::stock_total", "engine::direct_owner::stock_report", "engine::direct_owner::wide_commands", "gaudium_card::synapse::graph::GraphBuilder"], "move stock accounting into planning and pass graph facts into it"),
];

fn engine_rule(from: &[String], to: &[String]) -> Option<&'static str> {
    let source = family(from);
    let target = family(to);
    let shared = starts(from, "engine::shared");
    let planner = planning(from);
    if target.is_some() && source != target && (source.is_some() || shared || planner) {
        return Some("sibling family dependency");
    }
    if ((source.is_some() || shared) && starts(to, "engine::direct_worker"))
        || ((source == Some("qwen_image") || shared) && starts(to, "engine::direct_batch_worker"))
    {
        return Some("multi-family worker dependency");
    }
    if planner {
        let direct_worker = target.is_some()
            && matches!(to.get(2..4), Some([direct, worker])
                if direct == "direct" && matches!(worker.as_str(), "worker" | "batch_worker"));
        // These entry points are dispatched outside of the families' Direct worker modules.
        let worker_entry = has_prefix(
            to,
            &[
                "engine::serve_direct_worker",
                "engine::nemochonk::cards::direct_stage::live_worker::serve_live_card_worker",
                "engine::nemochonk::cards::direct_stage::ref_check::serve_ref_worker",
                "engine::nemochonk::cards::stage_loader::live::serve_load_worker",
                "engine::multi_card::live_bench::serve_transport_worker",
                "engine::multi_card::worker::serve::serve_card_worker",
                "engine::multi_card::worker::serve::serve_card_worker_with",
            ],
        );
        if direct_worker || worker_entry {
            return Some("worker dependency in planning or contracts");
        }
        if device(to) {
            return Some("device dependency in planning or contracts");
        }
    }
    if starts(from, "server::images") {
        if target.is_some_and(|f| f != "qwen_image") {
            return Some("image HTTP adapter dependency on a text family");
        }
        // These job and lifecycle types are intentionally exported by qwen_image.
        let image_api = has_prefix(
            to,
            &[
                "engine::qwen_image::direct::ImageJob",
                "engine::qwen_image::direct::lanes::ImageJob",
                "engine::qwen_image::direct::Prepared",
                "engine::qwen_image::direct::ResidentSession",
                "engine::qwen_image::direct::host",
                "engine::qwen_image::direct::lanes::host",
                "gaudium_card::live_report",
                "gaudium_card::live_profile",
            ],
        );
        if device(to) && !image_api {
            return Some("device dependency in the image HTTP adapter");
        }
    }
    None
}

fn engine_violations(tree: &Tree, require_legacy: bool) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    let mut legacy_seen = BTreeSet::new();
    let mut worker_name = false;
    for (index, r) in tree.references.iter().enumerate() {
        let from = &r.site.module;
        let owner = family(from);
        let wildcard_export = r
            .import
            .as_ref()
            .is_some_and(|(name, public)| *public && name == "*");
        if !wildcard_export
            && owner.is_none()
            && !planning(from)
            && !has_prefix(from, &["engine::shared", "server::images"])
        {
            continue;
        }
        for target in tree.targets(index) {
            if wildcard_export
                && (target == ["engine"]
                    || family(&target).is_some_and(|family| owner != Some(family)))
            {
                bad.insert(r.site.diagnostic(
                    &target.join("::"),
                    "wildcard re-export crosses model ownership",
                ));
                continue;
            }
            let Some(rule) = engine_rule(from, &target) else {
                continue;
            };
            let name = target.join("::");
            if LEGACY.iter().any(|(file, module, allowed, _)| {
                r.site.file == *file
                    && from.join("::") == *module
                    && allowed.contains(&name.as_str())
                    && r.import.as_ref().is_none_or(|(alias, _)| alias != "*")
            }) {
                legacy_seen.insert((r.site.file.as_str(), name));
            } else if r.site.file == "src/engine/qwen4/direct/mod.rs"
                && from == &segments("engine::qwen4::direct")
                && r.path == segments("crate::engine::direct_worker")
                && name == "engine::direct_worker"
                && r.import
                    .as_ref()
                    .is_some_and(|(alias, public)| *public && alias == "worker")
            {
                // Remove when callers start the worker through engine::direct_worker.
                worker_name = true;
            } else {
                bad.insert(r.site.diagnostic(&name, rule));
            }
        }
    }
    for (site, _, file, _) in &tree.overrides {
        if let Some(rest) = file.strip_prefix("src/engine/") {
            let physical = segments(&format!(
                "engine::{}",
                rest.trim_end_matches(".rs").replace('/', "::")
            ));
            if let Some(rule) = engine_rule(&site.module, &physical) {
                bad.insert(site.diagnostic(file, rule));
            }
        }
    }
    if require_legacy {
        for &(file, _, paths, removal) in LEGACY {
            for &path in paths {
                if !legacy_seen.contains(&(file, path.to_owned())) {
                    bad.insert(format!(
                        "{file} -> {path}: remove stale exception ({removal})"
                    ));
                }
            }
        }
        if !worker_name {
            bad.insert("remove the stale Qwen 4 worker re-export exception".to_owned());
        }
    }
    bad
}

fn rattle_import_violations(tree: &Tree, root: &str) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    for (index, r) in tree.references.iter().enumerate() {
        for target in tree.targets(index) {
            let Some(to) = target.first().map(String::as_str) else {
                continue;
            };
            let from = r.site.module.first().map(String::as_str);
            let rule = if matches!(to, "gaudium" | "g2cf_exec" | "g2cf_proto" | "g2cf_mme_desc")
                || to.starts_with("gaudium_")
            {
                "OpenRattle and its Rust bindings must stay below the host and device crates"
            } else if from.is_some_and(|from| from != to) && tree.modules.contains(&target[..1]) {
                if matches!(from, Some("model_spec" | "model_text" | "nemochonk_spec"))
                    && starts(&target, "files::json")
                {
                    continue;
                }
                "OpenRattle topics can depend on their own modules and the shared JSON parser"
            } else {
                continue;
            };
            bad.insert(r.site.diagnostic(&target.join("::"), rule));
        }
    }
    for (site, _, file, _) in &tree.overrides {
        let Some(relative) = file.strip_prefix(root) else {
            bad.insert(site.diagnostic(file, "OpenRattle path override leaves its source tree"));
            continue;
        };
        let top = relative.split(['/', '.']).next().unwrap();
        if site.module.first().is_some_and(|from| from != top)
            && tree.modules.contains(&[top.to_owned()][..])
        {
            bad.insert(site.diagnostic(file, "OpenRattle path override enters another topic"));
        }
    }
    bad
}

fn binding_violations(host: &Tree, rattle: &Tree) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    let mut exports = BTreeMap::new();
    for (site, name) in &rattle.exports {
        if exports.insert(name, site).is_some() {
            bad.insert(site.diagnostic(name, "duplicate OpenRattle export"));
        }
    }
    let mut bound = BTreeSet::new();
    for (site, name) in &host.bindings {
        let Some(export) = exports.get(name) else {
            bad.insert(site.diagnostic(name, "C binding has no OpenRattle export"));
            continue;
        };
        if !bound.insert(name) {
            bad.insert(site.diagnostic(name, "duplicate Rust binding for OpenRattle export"));
        }
        // The optional trial shim is exposed at the Rust root. Drop the mapping if the
        // Rust wrapper moves into a trial module or the shim is removed.
        let trial =
            name == "gr_trial_panic" && site.module.is_empty() && export.module == ["trial"];
        if !trial && site.module.first() != export.module.first() {
            bad.insert(site.diagnostic(
                name,
                &format!(
                    "C binding belongs to {} [{}]",
                    export.file,
                    export.module.join("::")
                ),
            ));
        }
    }
    for (name, site) in exports {
        if !bound.contains(name) {
            bad.insert(site.diagnostic(name, "OpenRattle export has no Rust binding"));
        }
    }
    bad
}

fn disk_tree(root: &str) -> Tree {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    Tree::walk(root, |f| match std::fs::read_to_string(crate_dir.join(f)) {
        Ok(src) => Some(src),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => panic!("{f}: {err}"),
    })
}

#[test]
fn no_sibling_model_family_imports() {
    let tree = disk_tree("src/lib.rs");
    for family in FAMILIES {
        let name = segments(&format!("engine::{family}"));
        assert!(tree.modules.contains(&name), "missing family {family}");
    }
    assert!(tree.modules.contains(&segments("server::images::lanes")));
    assert!(tree
        .modules
        .contains(&segments("engine::qwen_image::direct::lanes")));
    let bad = engine_violations(&tree, true);
    assert!(
        bad.is_empty(),
        "architecture violations:\n{}",
        bad.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn openrattle_imports_and_bindings_follow_module_ownership() {
    let host = disk_tree("rattle/src/lib.rs");
    let rattle = disk_tree("rattle/rt/src/lib.rt");
    for owner in [
        "bounds",
        "files",
        "gguf",
        "grammar",
        "media",
        "model_spec",
        "model_text",
        "nemochonk_spec",
        "safety",
        "server_text",
        "tokenizer",
        "video",
    ] {
        let owner = segments(owner);
        assert!(
            host.modules.contains(&owner) && rattle.modules.contains(&owner),
            "missing OpenRattle owner {owner:?}"
        );
    }
    let mut bad = rattle_import_violations(&host, "rattle/src/");
    bad.extend(rattle_import_violations(&rattle, "rattle/rt/src/"));
    bad.extend(binding_violations(&host, &rattle));
    assert!(
        bad.is_empty(),
        "architecture violations:\n{}",
        bad.into_iter().collect::<Vec<_>>().join("\n")
    );
}

fn fixture(root: &str, files: &[(&str, &str)]) -> Tree {
    Tree::walk(root, |name| {
        files
            .iter()
            .find(|(file, _)| *file == name)
            .map(|(_, src)| (*src).to_owned())
    })
}

#[test]
fn family_and_planning_checks_follow_aliases_and_path_overrides() {
    let tree = fixture(
        "src/lib.rs",
        &[
            (
                "src/lib.rs",
                r#"
            pub mod engine;
            #[path = "engine/qwen3/detail.rs"]
            mod bridge;
            pub mod registry {
                pub use crate::engine::{qwen3 as Text, qwen_image as Picture};
                pub use g2cf_exec::runtime::dag as Binder;
            }
            pub mod server {
                mod images {
                    use crate::engine::qwen_image::ResidentSession;
                    use crate::registry::Binder::DagSession;
                }
            }
        "#,
            ),
            (
                "src/engine.rs",
                r##"
            pub mod qwen3 { use crate::registry::Picture::ResidentSession; }
            pub mod shared { pub use crate::registry::Picture as Hidden; }
            pub mod direct_plans {
                fn with_alias() {
                    use crate::registry as facade;
                    let _ = facade::Binder::DagSession::prepare();
                }
                use g2cf_exec::{arena::Span, packets::dag::Node};
                // use g2cf_exec::runtime::dag::DagSession;
                const EXAMPLE: &str = r#"g2cf_exec::scal::Device"#;
            }
            pub mod qwen_image;
        "##,
            ),
            (
                "src/engine/qwen_image/mod.rs",
                r#"
            #[path = "neutral.rs"]
            mod helpers;
            #[path = "../qwen3/detail.rs"]
            mod hidden;
            pub(crate) use direct::ResidentSession;
            mod direct { pub struct ResidentSession; }
        "#,
            ),
            (
                "src/engine/qwen_image/neutral.rs",
                r#"
            use crate::{self as root};
            pub use root::registry::{Text::{self as decoder},};
            use root::bridge::Bypass;
            use super::direct::ResidentSession;
        "#,
            ),
            ("src/engine/qwen3/detail.rs", ""),
        ],
    );
    let bad = engine_violations(&tree, false);
    for (at, path) in [
        ("engine::qwen3", "engine::qwen_image::ResidentSession"),
        ("engine::shared", "engine::qwen_image"),
        ("engine::qwen_image::helpers", "engine::qwen3"),
        ("engine::qwen_image::helpers", "engine::qwen3::detail::Bypass"),
        ("engine::qwen_image", "src/engine/qwen3/detail.rs"),
        (
            "engine::direct_plans",
            "g2cf_exec::runtime::dag::DagSession::prepare",
        ),
        ("server::images", "g2cf_exec::runtime::dag::DagSession"),
    ] {
        let expected = format!("[{at}] -> {path}:");
        assert!(
            bad.iter().any(|e| e.contains(&expected)),
            "missing {expected} in {bad:#?}"
        );
    }
    assert!(
        bad.iter().all(|e| ![
            "::Span",
            "::Node",
            "::scal",
            "server::images] -> engine::qwen_image"
        ]
        .iter()
        .any(|ok| e.contains(ok))),
        "{bad:#?}"
    );
}

#[test]
fn planners_cannot_import_worker_entry_points() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
            mod engine {
                mod gemma4 {
                    mod direct {
                        pub use worker::serve_worker;
                        mod worker { pub fn serve_worker() {} }
                        struct Layout;
                        mod plan {
                            use super::{serve_worker as dispatch, Layout};
                        }
                        mod runtime {
                            use super::serve_worker;
                        }
                    }
                }
                mod qwen4 {
                    mod direct {
                        mod batch_worker { pub fn serve_worker() {} }
                        mod planner {
                            use super::batch_worker::serve_worker;
                        }
                    }
                }
                mod nemochonk {
                    mod cards {
                        pub mod direct_stage {
                            pub use live_worker::serve_live_card_worker;
                            mod live_worker { pub fn serve_live_card_worker() {} }
                            pub struct BorderBanksLayout;
                        }
                    }
                    mod experts {
                        mod direct_kernels {
                            mod contracts {
                                use super::super::super::cards::direct_stage::{
                                    serve_live_card_worker, BorderBanksLayout,
                                };
                            }
                        }
                    }
                }
            }
            "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 3, "{bad:#?}");
    for expected in [
        "[engine::gemma4::direct::plan] -> engine::gemma4::direct::worker::serve_worker",
        "[engine::qwen4::direct::planner] -> engine::qwen4::direct::batch_worker::serve_worker",
        concat!(
            "[engine::nemochonk::experts::direct_kernels::contracts] -> ",
            "engine::nemochonk::cards::direct_stage::live_worker::serve_live_card_worker"
        ),
    ] {
        let expected = format!("{expected}: worker dependency in planning or contracts");
        assert!(bad.iter().any(|edge| edge.ends_with(&expected)), "{bad:#?}");
    }
}

#[test]
fn conditional_module_paths_include_default_and_alternate_sources() {
    let tree = fixture(
        "src/lib.rs",
        &[
            ("src/lib.rs", "mod engine;"),
            (
                "src/engine.rs",
                r#"
                #[cfg_attr(all(feature = "demo", unix), allow(dead_code), path = "engine/demo.rs")]
                mod direct_plans;
                #[cfg(all(feature = "demo", unix))]
                #[cfg_attr(feature = "demo", cfg_attr(unix, path = "engine/graph_demo.rs"))]
                mod direct_graph;
                "#,
            ),
            (
                "src/engine/direct_plans.rs",
                "use g2cf_exec::runtime::BaseSession as api;",
            ),
            (
                "src/engine/demo.rs",
                "mod detail;\nuse g2cf_exec::runtime::DemoSession;\nuse std::mem as api;\n\
                 fn probe() { let _ = api::size_of::<u32>(); }",
            ),
            (
                "src/engine/detail.rs",
                "use g2cf_exec::runtime::NestedSession;",
            ),
            (
                "src/engine/graph_demo.rs",
                "use g2cf_exec::runtime::GraphSession;",
            ),
        ],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 4, "{bad:#?}");
    for expected in [
        "src/engine/direct_plans.rs:1 [engine::direct_plans] -> g2cf_exec::runtime::BaseSession",
        "src/engine/demo.rs:2 [engine::direct_plans] -> g2cf_exec::runtime::DemoSession",
        "src/engine/detail.rs:1 [engine::direct_plans::detail] -> g2cf_exec::runtime::NestedSession",
        "src/engine/graph_demo.rs:1 [engine::direct_graph] -> g2cf_exec::runtime::GraphSession",
    ] {
        let expected = format!("{expected}: device dependency in planning or contracts");
        assert!(bad.contains(&expected), "missing {expected} in {bad:#?}");
    }
}

#[test]
fn inline_conditional_path_walks_both_child_directories() {
    let tree = fixture(
        "src/lib.rs",
        &[
            ("src/lib.rs", "mod engine;"),
            ("src/engine.rs", "mod qwen3; mod qwen4 {}"),
            (
                "src/engine/qwen3.rs",
                r#"
            #[cfg_attr(feature = "demo", path = "alt")]
            mod tests { mod hooks; }
        "#,
            ),
            (
                "src/engine/qwen3/tests/hooks.rs",
                "use crate::engine::qwen4::DefaultHook;",
            ),
            (
                "src/engine/alt/hooks.rs",
                "use crate::engine::qwen4::DemoHook;",
            ),
        ],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 2, "{bad:#?}");
    for (file, name) in [
        ("src/engine/qwen3/tests/hooks.rs", "DefaultHook"),
        ("src/engine/alt/hooks.rs", "DemoHook"),
    ] {
        let expected = format!(
            "{file}:1 [engine::qwen3::tests::hooks] -> engine::qwen4::{name}: sibling family dependency"
        );
        assert!(bad.contains(&expected), "missing {expected} in {bad:#?}");
    }
}

#[test]
fn mutually_exclusive_feature_imports_do_not_mix_aliases() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod neutral { pub fn run() {} }
        mod facade { pub use crate::switch::run as execute; }
        mod switch {
            #[cfg(all(feature = "demo", unix))]
            pub use crate::engine::qwen4::run;
            #[cfg(not(feature = "demo"))]
            pub use crate::neutral::run;
        }
        mod engine {
            mod qwen4 { pub fn run() {} }
            mod qwen3 {
                #[cfg(not(feature = "demo"))]
                use crate::facade::execute;
                #[cfg(feature = "demo")]
                mod active { use crate::facade::execute; }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 1, "{bad:#?}");
    assert!(
        bad.iter().any(|edge| edge
            .ends_with("[engine::qwen3::active] -> engine::qwen4::run: sibling family dependency")),
        "{bad:#?}"
    );
}

#[test]
fn wildcard_exports_cannot_hide_a_family_dependency() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod facade {
            use crate::engine::qwen4 as sibling;
            pub(crate) use sibling::*;
            pub(crate) use crate::neutral::*;
        }
        mod neutral { pub fn shared() {} }
        mod engine {
            pub mod qwen4 { pub fn execute() {} }
            mod qwen3 { use crate::facade::execute; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(
        bad,
        BTreeSet::from([
            "src/lib.rs:4 [facade] -> engine::qwen4: wildcard re-export crosses model ownership"
                .to_owned(),
            "src/lib.rs:10 [engine::qwen3] -> engine::qwen4::execute: sibling family dependency"
                .to_owned(),
        ])
    );
}

#[test]
fn public_glob_chains_resolve_named_re_exports() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod bridge {
            pub use crate::engine::qwen4::run;
            pub fn shared() {}
        }
        mod relay { pub use crate::bridge::*; }
        mod facade { pub use crate::relay::*; }
        mod engine {
            pub mod qwen4 { pub fn run() {} }
            mod qwen3 {
                fn probe() {
                    crate::facade::shared();
                    crate::facade::run();
                }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(
        bad,
        BTreeSet::from([
            "src/lib.rs:13 [engine::qwen3] -> engine::qwen4::run: sibling family dependency"
                .to_owned()
        ])
    );
}

#[test]
fn feature_constraints_apply_inside_function_bodies() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod neutral { pub fn run() {} }
        mod facade {
            #[cfg(feature = "demo")]
            pub use crate::engine::qwen4::run;
            #[cfg(not(feature = "demo"))]
            pub use crate::neutral::run;
        }
        mod engine {
            pub mod qwen4 { pub fn run() {} }
            mod qwen3 {
                #[cfg(not(feature = "demo"))]
                pub(crate) async unsafe fn fallback<F: Fn() -> u32>() {
                    if true { crate::facade::run(); }
                }
                #[cfg(feature = "demo")]
                fn enabled() {
                    crate::facade::run();
                }
                fn either() {
                    crate::facade::run();
                }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(
        bad,
        BTreeSet::from([
            "src/lib.rs:18 [engine::qwen3] -> engine::qwen4::run: sibling family dependency"
                .to_owned(),
            "src/lib.rs:21 [engine::qwen3] -> engine::qwen4::run: sibling family dependency"
                .to_owned(),
        ])
    );
}

#[test]
fn openrattle_checks_topic_edges_and_c_symbol_ownership() {
    let host = fixture(
        "rattle/src/lib.rs",
        &[
            (
                "rattle/src/lib.rs",
                r#"
            pub mod files;
            pub mod model_spec {
                use crate::json::Parsed;
                extern crate gaudium_card as neutral;
                use neutral::synapse::graph::GraphBuilder;
                extern "C" {
                    #[link_name = "gr_jpeg"]
                    fn layout();
                    fn gr_missing();
                }
            }
            pub use files::json;
        "#,
            ),
            ("rattle/src/files.rs", "pub mod json {}"),
        ],
    );
    let rattle = fixture(
        "rattle/rt/src/lib.rt",
        &[
            (
                "rattle/rt/src/lib.rt",
                r#"
            mod files;
            use files::json;
            mod media;
            mod model_text {
                use crate::json::Node;
                use super::helper::Image as WrongOwner;
            }
            mod helper { pub use super::media as Image; }
        "#,
            ),
            ("rattle/rt/src/files.rt", "pub mod json {}"),
            (
                "rattle/rt/src/media.rt",
                r#"pub extern "C" fn gr_jpeg() {}"#,
            ),
        ],
    );
    let mut bad = rattle_import_violations(&host, "rattle/src/");
    bad.extend(rattle_import_violations(&rattle, "rattle/rt/src/"));
    bad.extend(binding_violations(&host, &rattle));
    for expected in [
        "[model_spec] -> gaudium_card::synapse::graph::GraphBuilder:",
        "[model_text] -> media:",
        "[model_spec] -> gr_jpeg: C binding belongs to rattle/rt/src/media.rt [media]",
        "[model_spec] -> gr_missing: C binding has no OpenRattle export",
    ] {
        assert!(
            bad.iter().any(|e| e.contains(expected)),
            "missing {expected} in {bad:#?}"
        );
    }
    assert!(
        bad.iter().all(|e| !e.contains("files::json")
            && !e.contains("gr_jpeg: OpenRattle export has no Rust binding")),
        "{bad:#?}"
    );
}
