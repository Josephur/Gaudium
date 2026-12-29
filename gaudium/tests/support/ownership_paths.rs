//! Dependency checks over the checked-in Rust and OpenRattle module trees.
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

#[path = "ownership_tokens.rs"]
mod ownership_tokens;
pub(super) use ownership_tokens::{tokens, Tok};

pub(super) type Module = Vec<String>;
type Scope = Vec<usize>;

pub(super) fn segments(path: &str) -> Module {
    path.split("::").map(str::to_owned).collect()
}

pub(super) fn starts(path: &[String], prefix: &str) -> bool {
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
        // As in segments("::name"), an empty first segment marks an external root.
        path.push(String::new());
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
pub(super) struct Site {
    pub(super) file: String,
    pub(super) module: Module,
    pub(super) line: usize,
}

impl Site {
    pub(super) fn diagnostic(&self, target: &str, rule: &str) -> String {
        format!(
            "{}:{} [{}] -> {target}: {rule}",
            self.file,
            self.line,
            self.module.join("::")
        )
    }
}

pub(super) struct Reference {
    pub(super) site: Site,
    scope: Scope,
    features: Features,
    pub(super) path: Module,
    call: bool,
    // Type aliases and in-place paths never qualify for an import re-export exception.
    pub(super) import: Option<(String, bool)>,
}

/// Keep only feature requirements that follow from an attribute. Unknown predicates
/// leave the edge possible, so a source change cannot hide a forbidden import.
#[derive(Clone, Default, PartialEq, Eq)]
pub(super) struct Features {
    required: BTreeMap<String, bool>,
    conflict: bool,
    uncertain: bool,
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
        result.uncertain |= other.uncertain;
        for (name, &enabled) in &other.required {
            result.require(name.clone(), enabled);
        }
        result
    }

    /// A binding is guaranteed if its conditions hold here, or if bindings
    /// cover both values of one remaining feature. Keep other globs possible.
    fn covered_by<'a>(&self, bindings: impl Iterator<Item = &'a Self>) -> bool {
        let mut alternatives = BTreeMap::new();
        for binding in bindings {
            if binding.uncertain || self.and(binding).conflict {
                continue;
            }
            let mut missing = binding
                .required
                .iter()
                .filter(|(name, _)| !self.required.contains_key(*name));
            let Some((name, &enabled)) = missing.next() else {
                return true;
            };
            if missing.next().is_none()
                && alternatives
                    .insert(name, enabled)
                    .is_some_and(|old| old != enabled)
            {
                return true;
            }
        }
        false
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

pub(super) fn function_body(signature: &[(Tok, usize)]) -> Option<usize> {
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
pub(super) struct Tree {
    pub(super) files: BTreeSet<String>,
    pub(super) modules: BTreeSet<Module>,
    pub(super) references: Vec<Reference>,
    imports: BTreeMap<(Module, Scope, String), Vec<usize>>,
    type_declarations: BTreeMap<Module, Vec<Features>>,
    call_declarations: BTreeMap<Module, Vec<Features>>,
    pub(super) overrides: Vec<(Site, Module, String, Features)>,
    override_targets: BTreeMap<Module, Vec<(Module, Features)>>,
    pub(super) exports: Vec<(Site, String)>,
    pub(super) bindings: Vec<(Site, String)>,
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
        self.files.insert(file.to_owned());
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
            if let [(Tok::Word(kind), _), (Tok::Word(name), _), ..] = &t[i..] {
                let declares_type =
                    matches!(kind.as_str(), "struct" | "enum" | "union" | "trait" | "mod");
                // A tuple constructor binds a value too. A braced struct does not.
                let callable = kind == "fn" || (kind == "struct" && punct(i + 2, '('));
                if (declares_type || callable) && scope().is_empty() {
                    let mut declared = at.clone();
                    declared.push(name.clone());
                    if declares_type {
                        self.type_declarations
                            .entry(declared.clone())
                            .or_default()
                            .push(features());
                    }
                    if callable {
                        self.call_declarations
                            .entry(declared)
                            .or_default()
                            .push(features());
                    }
                }
            }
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
                            if name == "cfg" && !cfg_features(args, true, &mut item_features) {
                                item_features.uncertain = true;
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
                Tok::Word(w)
                    if w == "use"
                        || (w == "extern" && is(i + 1, "crate"))
                        || (w == "type" && punct(i + 2, '=') && scope().is_empty()) =>
                {
                    // A module-level `type Name = path;` forwards the path under Name.
                    // Reuse the import walker so local aliases and re-exports compose.
                    let mut end = i + match w.as_str() {
                        "use" => 1,
                        "type" => 3,
                        _ => 2,
                    };
                    let mut imports = Vec::new();
                    use_tree(&t, &mut end, &[], &mut imports);
                    if w == "type" {
                        if let (Tok::Word(name), [alias]) = (&t[i + 1].0, imports.as_mut_slice()) {
                            alias.name.clone_from(name);
                        }
                    }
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
                            call: false,
                            import: (w != "type").then_some((name, public)),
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
                Tok::Word(w)
                    if t.get(i + 1).is_some_and(|x| x.0 == Tok::Sep)
                        && !matches!(
                            w.as_str(),
                            "return"
                                | "as"
                                | "impl"
                                | "for"
                                | "dyn"
                                | "yield"
                                | "match"
                                | "in"
                                | "if"
                                | "while"
                                | "break"
                                | "let"
                        ) =>
                {
                    let mut path = vec![w.clone()];
                    if i > 0 && t[i - 1].0 == Tok::Sep {
                        path.insert(0, String::new());
                    }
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
                            call: punct(end + 1, '('),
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
    pub(super) fn targets(&self, source: usize) -> BTreeSet<Module> {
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
                Some("") => {
                    // Absolute paths bypass both local and crate-root bindings.
                    targets.insert(path[1..].to_vec());
                    continue;
                }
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
            // Follow SDK, Synapse and OpenRattle glob members even outside the source tree.
            // Other external globs may expose host data alongside local items.
            let namespace = &target[..target.len() - glob_tail];
            let glob_tail = if self.modules.contains(namespace)
                || has_prefix(
                    &target,
                    &["g2cf_exec", "gaudium_card::synapse", "gaudium_rattle"],
                ) {
                0
            } else {
                glob_tail
            };
            // A named alias replaces one component. A glob forwards the entire suffix
            // to the re-exported namespace, where a name or another glob can resolve it.
            for j in 0..target.len() - glob_tail {
                let lookup = |name: &str| {
                    self.imports
                        .get(&(target[..j].to_vec(), Scope::new(), name.to_owned()))
                };
                let named = lookup(&target[j]);
                for (ids, suffix, glob) in [
                    (named, &target[j + 1..], false),
                    (lookup("*"), &target[j..], true),
                ] {
                    if let Some(ids) = ids {
                        if glob {
                            // Only the last component of a qualified call is a value.
                            // Keep the original call site across re-export hops.
                            let call = self.references[source].call && j + 1 == target.len();
                            let imports = named
                                .into_iter()
                                .flatten()
                                .map(|&id| &self.references[id])
                                .filter(|r| !call || r.import.is_some())
                                .map(|r| &r.features);
                            let declarations = if call {
                                &self.call_declarations
                            } else {
                                &self.type_declarations
                            };
                            let declared = declarations.get(&target[..=j]).into_iter().flatten();
                            if features.covered_by(imports.chain(declared)) {
                                continue;
                            }
                        }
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
            // Shared sources under the repository root stay relative to the crate,
            // so that their references are checked as well.
            Component::ParentDir if clean.file_name().is_none() => clean.push(part),
            Component::ParentDir => {
                clean.pop();
            }
            Component::CurDir => {}
            _ => clean.push(part),
        }
    }
    clean.to_str().unwrap().to_owned()
}

pub(super) fn disk_tree(root: &str) -> Tree {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    Tree::walk(root, |f| match std::fs::read_to_string(crate_dir.join(f)) {
        Ok(src) => Some(src),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(err) => panic!("{f}: {err}"),
    })
}

pub(super) fn fixture(root: &str, files: &[(&str, &str)]) -> Tree {
    Tree::walk(root, |name| {
        files
            .iter()
            .find(|(file, _)| *file == name)
            .map(|(_, src)| (*src).to_owned())
    })
}

pub(super) fn has_prefix(path: &[String], prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| starts(path, p))
}

/// Shared graph construction is pure. The experts module also has separate
/// execution submodules, so only its own graph and lowering code belongs here.
pub(super) fn neutral_builder(path: &[String]) -> bool {
    path == ["engine", "direct_experts"]
        || has_prefix(
            path,
            &[
                "engine::direct_fp8",
                "engine::direct_gdn::graph",
                "engine::sampler",
                "engine::shared::gdn_prefill",
                "engine::shared::wave_graph",
            ],
        )
}
