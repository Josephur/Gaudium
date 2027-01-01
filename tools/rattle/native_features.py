"""Cargo feature resolution for the crates of a native OpenRattle build."""

import identity

ROOT = "gaudium"
RELEASE = "release"  # of [features] in gaudium/Cargo.toml: `cargo build --release --features release`


def read_manifest(path):
    try:
        import tomllib
    except ModuleNotFoundError as error:
        raise identity.IdentityError("reading Cargo.toml needs Python 3.11 or later") from error
    with path.open("rb") as manifest:
        return tomllib.load(manifest)


def resolve(engine, selected=(RELEASE,), root=ROOT, tests=False):
    """Return {package: features} as Cargo enables them for `selected` features of the package `root`.

    `engine` is the folder of that package. `tests` adds the features that its dev-dependencies ask for.
    A feature the native build cannot take is refused by name, never left out.
    """
    selected = tuple(selected)
    scope = " of the release" if selected == (RELEASE,) else ""
    packages, enabled = {}, {}

    def load(name, folder):
        """The packages of this repository that every build of the engine contains."""
        packages[name] = read_manifest(folder / "Cargo.toml")
        enabled[name] = set()
        for dependency, about in packages[name].get("dependencies", {}).items():
            if isinstance(about, dict) and "path" in about and not about.get("optional") \
                    and dependency not in packages:
                load(dependency, folder / about["path"])

    def enable(name, feature, listed):
        def refuse(why):
            raise identity.IdentityError(
                f"the native build cannot take the feature {listed}{scope}: {why}")

        table = packages[name].get("features", {})
        if feature not in table:
            refuse(f"the package {name} has no feature {feature}")
        if feature in enabled[name]:
            return
        enabled[name].add(feature)
        for item in table[feature]:
            if (name, feature) == (ROOT, RELEASE):
                listed = item
            package, slash, forwarded = item.removeprefix("dep:").partition("/")
            if not slash and not item.startswith("dep:"):
                enable(name, item, listed)
            elif slash and package.removesuffix("?") in packages:
                enable(package.removesuffix("?"), forwarded, listed)
            elif not package.endswith("?"):
                refuse(f"it needs the package {package}")

    load(root, engine)
    for name, manifest in packages.items():
        if "default" in manifest.get("features", {}):
            enable(name, "default", "default")
        for dependency, about in manifest.get("dependencies", {}).items():
            if dependency in packages:
                for feature in about.get("features", ()):
                    enable(dependency, feature, f"{dependency}/{feature}")
    for dependency, about in packages[root].get("dev-dependencies", {}).items() if tests else ():
        if dependency not in packages:
            raise identity.IdentityError(f"the tests of {root} need the package {dependency}")
        for feature in about.get("features", ()):
            enable(dependency, feature, f"{dependency}/{feature}")
    for feature in selected:
        enable(root, feature, feature)
    return {name: sorted(features) for name, features in enabled.items()}
