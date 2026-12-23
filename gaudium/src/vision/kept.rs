//! Encoded images and audio clips kept from one request to the next.
use super::PreparedImage;
use std::sync::Arc;

/// An encoder input with its embedding rows (BF16).
pub(crate) type Encoded<T = PreparedImage> = (T, Arc<Vec<u16>>);

/// The encoder inputs of the last request that had some, and their embedding rows. A conversation
/// sends its earlier images and clips again with every turn; an equal input is not encoded again.
pub(crate) struct Kept<T>(Vec<Encoded<T>>);

pub(crate) type KeptImages = Kept<PreparedImage>;

impl<T> Default for Kept<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: PartialEq> Kept<T> {
    /// The rows of every input, and how many of them were not encoded now. `encode` gets the
    /// inputs the last request did not hold, each once, and returns the rows of each. The inputs of
    /// this request (bounded by its image-token budget) replace the kept ones.
    // TODO(rusty-bends-overhaul): rows are reused only for an equal input, and at most one
    // request's inputs are kept.
    pub(crate) fn rows<E: From<String>>(
        &mut self,
        images: Vec<T>,
        encode: impl FnOnce(&[&T]) -> Result<Vec<Vec<u16>>, E>,
    ) -> Result<(&[Encoded<T>], usize), E> {
        let mut missing: Vec<&T> = Vec::new();
        for img in &images {
            if !self.0.iter().any(|(k, _)| k == img) && !missing.contains(&img) {
                missing.push(img);
            }
        }
        let fresh = if missing.is_empty() { Vec::new() } else { encode(&missing)? };
        if fresh.len() != missing.len() {
            return Err(E::from("vision encoder skipped an image".into()));
        }
        let fresh: Vec<_> = missing.into_iter().zip(fresh.into_iter().map(Arc::new)).collect();
        let rows: Vec<Arc<Vec<u16>>> = images
            .iter()
            .map(|img| {
                let mut held = self.0.iter().map(|(k, r)| (k, r)).chain(fresh.iter().map(|(k, r)| (*k, r)));
                held.find(|(k, _)| *k == img).map(|(_, r)| r.clone())
            })
            .collect::<Option<_>>()
            .ok_or_else(|| E::from("vision encoder skipped an image".into()))?;
        let reused = images.len() - fresh.len();
        drop(fresh);
        self.0 = images.into_iter().zip(rows).collect();
        Ok((&self.0, reused))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_image_is_encoded_once() {
        let img = |v: u16| PreparedImage {
            src_width: 28,
            src_height: 28,
            width: 28,
            height: 28,
            grid_h: 2,
            grid_w: 2,
            row_len: 1,
            merge: 2,
            pixels: vec![v; 4],
        };
        let mut kept = KeptImages::default();
        let mut ran = Vec::new();
        let mut turn = |kept: &mut KeptImages, images: Vec<PreparedImage>| {
            let (rows, reused) = kept
                .rows::<String>(images, |missing| {
                    ran.extend(missing.iter().map(|i| i.pixels[0]));
                    Ok(missing.iter().map(|i| vec![i.pixels[0]; 2]).collect())
                })
                .unwrap();
            (rows.iter().map(|(_, r)| r[0]).collect::<Vec<_>>(), reused)
        };
        assert_eq!(turn(&mut kept, vec![img(1)]), (vec![1], 0));
        // the next turn repeats it, and shows a new one twice
        assert_eq!(turn(&mut kept, vec![img(1), img(2), img(2)]), (vec![1, 2, 2], 2));
        // only the last request's inputs are kept
        assert_eq!(turn(&mut kept, vec![img(2)]), (vec![2], 1));
        assert_eq!(turn(&mut kept, vec![img(1)]), (vec![1], 0));
        assert_eq!(ran, [1, 2, 1]);
        // a failed encode keeps what was there
        assert!(kept.rows(vec![img(3)], |_| Err::<_, String>("cancelled".into())).is_err());
        assert!(kept.rows::<String>(vec![img(3)], |_| Ok(Vec::new())).is_err());
        assert_eq!(kept.0.len(), 1);
    }
}
