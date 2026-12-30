//! The image command: one prompt from the command line to a PNG file.

use super::*;

struct Command {
    model: PathBuf,
    kernels: PathBuf,
    output: PathBuf,
    latents: Option<PathBuf>,
    precision: WeightPrecision,
    request: Request,
    files: Vec<PathBuf>,
    rapid: Option<rapid::Variant>,
}
impl Command {
    fn parse(args: &[String]) -> Result<Self> {
        let mut values = std::collections::BTreeMap::new();
        let mut files = Vec::new();
        let mut args = args.iter().map(String::as_str);
        while let Some(flag) = args.next() {
            let value = match flag {
                "--rgba" => "true",
                "--model" | "--kernels" | "--image" | "--output" | "--precision" | "--prompt"
                | "--image-latents" | "--seed" | "--size" | "--steps" | "--rapid-image" => args
                    .next()
                    .ok_or_else(|| format!("missing value for {flag}"))?,
                _ => return Err(format!("unsupported --generate-image option {flag}")),
            };
            if flag == "--image" {
                files.push(PathBuf::from(value))
            } else if values.insert(flag, value).is_some() {
                return Err(format!("duplicate {flag}"));
            }
        }
        let precision =
            WeightPrecision::parse(values.get("--precision").copied().unwrap_or("auto"))
                .ok_or("invalid image precision")?;
        let request = Request::new(
            values
                .get("--prompt")
                .ok_or("missing --prompt")?
                .to_string(),
            values.get("--size").copied().unwrap_or("1024x1024"),
            values
                .get("--seed")
                .copied()
                .unwrap_or("0")
                .parse()
                .map_err(err)?,
            values
                .get("--steps")
                .map(|s| s.parse())
                .transpose()
                .map_err(err)?,
            values.contains_key("--rgba"),
        )?;
        let latents = values.get("--image-latents").map(PathBuf::from);
        if let Some(path) = &latents {
            if values.contains_key("--rapid-image") {
                return Err("--image-latents requires a single render".into());
            }
            if path.as_os_str().is_empty()
                || values.get("--output").is_some_and(|s| path == Path::new(s))
            {
                return Err("provide a separate --image-latents file".into());
            }
        }
        Ok(Self {
            latents,
            model: PathBuf::from(values.get("--model").ok_or("missing --model")?),
            kernels: values
                .get("--kernels")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("GAUDIUM_KERNELS").map(PathBuf::from))
                .unwrap_or_default(),
            output: PathBuf::from(values.get("--output").ok_or("missing --output")?),
            precision,
            request,
            files,
            rapid: values
                .get("--rapid-image")
                .map(|v| rapid::Variant::parse(v))
                .transpose()?,
        })
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let mut cmd = Command::parse(args)?;
    let m = Model::open(&cmd.model, cmd.precision)?;
    for file in cmd.files {
        cmd.request
            .reference(&m, &std::fs::read(&file).map_err(err)?)?;
    }
    crate::signals::install();
    let png = if let Some(candidate) = cmd.rapid {
        rapid::screen(
            &m,
            &cmd.request,
            &cmd.kernels,
            candidate,
            &crate::signals::term_requested,
        )?
    } else if let Some(path) = cmd.latents {
        let (png, latent) = rapid::capture(
            &m,
            &cmd.request,
            &cmd.kernels,
            &crate::signals::term_requested,
        )?;
        write_new(&path, &crate::engine::rope::row_bytes(&latent))?;
        png
    } else {
        m.generate(
            &cmd.request,
            &cmd.kernels,
            &std::sync::atomic::AtomicBool::new(false),
            &crate::signals::term_requested,
            |step, total, _| {
                eprintln!("image step {step}/{total}");
                Ok(())
            },
        )?
    };
    write_new(&cmd.output, &png)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    std::fs::File::create_new(path)
        .and_then(|mut f| f.write_all(bytes))
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[test]
fn cli_wiring() {
    let args="--model turbo --prompt cloud --output a.png --size 512x768 --seed 14 --precision fp8 --steps 8 --rgba --image in.png";
    let parse =
        |s: &str| Command::parse(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>());
    let c = parse(args).unwrap();
    assert_eq!(c.request.tokens(), 32 * 48);
    assert_eq!(c.request.seed, 14);
    assert_eq!(c.precision, WeightPrecision::Fp8);
    assert!(c.request.rgba && c.files.len() == 1);
    assert!(parse(&format!("{args} --seed 16")).is_err());
    assert!(c.rapid.is_none() && c.latents.is_none());
    assert_eq!(
        parse(&format!("{args} --image-latents z.bin"))
            .unwrap()
            .latents
            .as_deref(),
        Some(Path::new("z.bin"))
    );
    assert!(parse(&format!("{args} --image-latents a.png")).is_err());
    assert!(parse(&format!("{args} --image-latents z.bin --rapid-image both")).is_err());
    assert!(parse(&format!("{args} --rapid-image auto")).is_err());
    assert_eq!(
        parse(&format!("{args} --rapid-image both")).unwrap().rapid,
        Some(rapid::Variant::Both)
    );
}
