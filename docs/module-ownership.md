# Module ownership checks

The ordinary Rust host suite checks the checked-in module trees for Gaudium, OpenRattle and the Rust wrapper in `gaudium/rattle`. The checks read sources and run without a card or an OpenRattle compiler. Run them from `gaudium/` with `cargo test --locked --lib family_imports_test` and `cargo test --locked --test neutral_graph_boundary`.

- The model families, including Qwen Image, can use shared code and their own modules. Family code cannot import a sibling or reach one through a named re-export. `engine::shared` stays below all the families. Qwen Image also stays independent of the text worker hosts.
- The Direct planning and contract modules named in the check, including Qwen Image configuration and weight planning, can use packet descriptions, shape facts and other host data. Live SDK sessions, device modules and worker entry points belong in execution. Composition modules such as `load_formats` select family implementations. The image HTTP adapter uses the job and session interface exported by Qwen Image and shared telemetry.
- OpenRattle source and Rust wrappers keep imports within their topic. The model specifications and model text code can share the file layer's JSON parser. The source check rejects imports back into the host and device crates. Each Rust C declaration in the wrapper must bind to one exported OpenRattle symbol from the same topic. The check follows explicit `link_name` attributes. The trial shim has a root wrapper until that wrapper moves into a trial module or the shim is removed.

The check takes module ownership from declarations. Literal `#[path]` and `cfg_attr` overrides apply to source files and inline module directories. The check walks each possible source and follows qualified paths, import aliases, named re-exports and public glob chains through checked-in modules. For example, an import or function body under `cfg(not(feature = "demo"))` can only follow aliases compatible with that requirement. The checker keeps other configurations possible, including alternatives controlled by target predicates.

A facade cannot use a wildcard re-export to expose a different family's namespace. The check follows potential public glob matches conservatively when names overlap. Review unqualified names from private wildcard imports, external glob members and generated source separately. Diagnostics identify the file and line, importing module and target path.

The exceptions in the test name the exact importing module and target and give a removal condition. When an edge disappears, remove its exception with it. The OpenRattle symbol check covers the declarations and their owners. The linked OpenRattle tests check ABI behavior.

The prompt planner and shared graph builders can use neutral graph types, model descriptions and packet data. They cannot import a model engine or a live session. Direct execution can use device services such as uploads, but must take graph types and operations from `crate::graph`. Both checks resolve aliases and re-exports before applying these rules.

The neutral graph boundary check counts Wave helper definitions across the workspace Rust source roots. Each helper has one definition in `gaudium_base::graph`, which the Synapse wrapper reuses.
