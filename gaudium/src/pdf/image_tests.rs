//! Page images (`image.rs`): scanned pages read as the images they draw, on small PDFs written
//! here.

use super::*;
use crate::vision::decode::{decode_image, DecodeLimits};

/// One page: its content stream and the image XObjects its resources name (`/Im1`, `/Im2`,
/// ...), each a whole stream object.
struct PageSpec<'a> {
    content: &'a [u8],
    images: Vec<Vec<u8>>,
}

fn scan(pages: &[PageSpec]) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let parent = p.reserve();
    let f1 = p.add(HELVETICA);
    let mut kids = Vec::new();
    for pg in pages {
        let content = p.add(stream("", pg.content));
        let mut xo = String::new();
        for (k, im) in pg.images.iter().enumerate() {
            let n = p.add(im);
            xo.push_str(&format!("/Im{} {n} 0 R ", k + 1));
        }
        kids.push(p.add(format!(
            "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R \
             /Resources << /Font << /F1 {f1} 0 R >> /XObject << {xo}>> >> >>"
        )));
    }
    let refs: Vec<String> = kids.iter().map(|k| format!("{k} 0 R")).collect();
    p.set(
        parent,
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", refs.join(" "), kids.len()),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {parent} 0 R >>"));
    p.table(catalog, "")
}

fn image(dict: &str, data: &[u8]) -> Vec<u8> {
    stream(&format!("/Type /XObject /Subtype /Image {dict}"), data)
}

const DRAW: &[u8] = b"q 612 0 0 792 0 0 cm /Im1 Do Q";

fn lim() -> ImageLimits {
    ImageLimits {
        max_bytes: 64 << 20,
        max_pixels: 64_000_000,
        max_items: 256,
    }
}

fn pixels(ppm: &[u8]) -> (usize, usize, Vec<u8>) {
    let img = decode_image(ppm, &DecodeLimits { max_pixels: 1 << 30 }).unwrap();
    (img.width, img.height, img.data)
}

#[test]
fn a_scanned_page_is_read_as_its_image_and_a_text_page_stays_text() {
    // 3x2 grey, 8 bits, through Flate
    let grey = image(
        "/Width 3 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
        &zlib_stored(&[0, 128, 255, 10, 20, 30]),
    );
    // a logo on the text page is not taken
    let logo = image("/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8", &[0]);
    let file = scan(&[
        PageSpec {
            content: b"BT /F1 12 Tf 72 700 Td (Cover text) Tj ET q 9 0 0 9 0 0 cm /Im1 Do Q",
            images: vec![logo],
        },
        PageSpec {
            content: DRAW,
            images: vec![grey],
        },
    ]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap();
    assert_eq!(e.images.len(), 1);
    assert_eq!(e.images[0].page, 2);
    assert_eq!(e.images[0].media, "image/x-portable-pixmap");
    let (w, h, rgb) = pixels(&e.images[0].bytes);
    assert_eq!((w, h), (3, 2));
    assert_eq!(rgb, [0, 0, 0, 128, 128, 128, 255, 255, 255, 10, 10, 10, 20, 20, 20, 30, 30, 30]);
    let text = e.text();
    assert!(text.contains("Cover text"), "{text}");
    assert!(text.contains("--- Page 2 ---\n[this page is scanned: it is shown as image 1 of this document]"), "{text}");
    // without images asked for, the text page alone is read
    let t = extract_text(&file, &Limits::default()).unwrap();
    assert!(t.images.is_empty());
    assert_eq!(t.pages[1].trim(), "");
}

#[test]
fn a_jpeg_is_handed_on_as_it_is() {
    let jpeg = [0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3, 0xFF, 0xD9];
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![image(
            "/Width 8 /Height 8 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode",
            &jpeg,
        )],
    }]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap();
    assert_eq!(e.images.len(), 1);
    assert_eq!(e.images[0].media, "image/jpeg");
    assert_eq!(e.images[0].bytes, jpeg);
    // a JPEG under another filter is read through it first
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![image(
            "/Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter [/FlateDecode /DCTDecode]",
            &zlib_stored(&jpeg),
        )],
    }]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap();
    assert_eq!(e.images[0].bytes, jpeg);
}

#[test]
fn filters_not_decoded_are_named() {
    let fax = image(
        "/Width 8 /Height 8 /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /CCITTFaxDecode",
        &[0; 8],
    );
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![fax.clone()],
    }]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap_err();
    assert!(matches!(e, Fail::NoPageImages { pages: 1, .. }), "{e:?}");
    let msg = e.to_string();
    assert!(msg.contains("page 1 draws an image in CCITTFaxDecode, which this server does not decode"), "{msg}");
    // beside a page that is read, the page that is not says why in the text
    let grey = image("/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8", &[7]);
    let file = scan(&[
        PageSpec {
            content: DRAW,
            images: vec![grey],
        },
        PageSpec {
            content: DRAW,
            images: vec![fax],
        },
    ]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap();
    assert_eq!(e.images.len(), 1);
    assert!(e.text().contains("[an image of this page was not read: an image in CCITTFaxDecode"), "{}", e.text());
    // a text-only model gets the refusal that names the scan
    let e = extract_text(&scan(&[PageSpec { content: DRAW, images: vec![] }]), &Limits::default())
        .unwrap_err();
    assert!(e.to_string().contains("read as images only by a model that takes images"), "{e}");
}

#[test]
fn colour_spaces_bit_depths_and_decode_arrays() {
    let one = |dict: &str, data: &[u8]| {
        let file = scan(&[PageSpec {
            content: DRAW,
            images: vec![image(dict, data)],
        }]);
        let e = extract(&file, &Limits::default(), Some(&lim())).unwrap();
        pixels(&e.images[0].bytes)
    };
    // RGB, 8 bits
    assert_eq!(one("/Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8", &[1, 2, 3]).2, [1, 2, 3]);
    // 1-bit grey, 3 pixels per row padded to a byte: 1 0 1 / 0 1 0
    let (w, h, rgb) = one(
        "/Width 3 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 1",
        &[0b1010_0000, 0b0100_0000],
    );
    assert_eq!((w, h), (3, 2));
    let grey: Vec<u8> = rgb.chunks(3).map(|p| p[0]).collect();
    assert_eq!(grey, [255, 0, 255, 0, 255, 0]);
    // the same with /Decode [1 0]: inverted
    let (_, _, rgb) = one(
        "/Width 3 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 1 /Decode [1 0]",
        &[0b1010_0000, 0b0100_0000],
    );
    let grey: Vec<u8> = rgb.chunks(3).map(|p| p[0]).collect();
    assert_eq!(grey, [0, 255, 0, 255, 0, 255]);
    // an image mask paints black where its sample is 0
    let (_, _, rgb) = one("/Width 2 /Height 1 /ImageMask true", &[0b0100_0000]);
    assert_eq!(rgb, [0, 0, 0, 255, 255, 255]);
    // CMYK: cyan, black
    let (_, _, rgb) = one(
        "/Width 2 /Height 1 /ColorSpace /DeviceCMYK /BitsPerComponent 8",
        &[255, 0, 0, 0, 0, 0, 0, 255],
    );
    assert_eq!(rgb, [0, 255, 255, 0, 0, 0]);
    // 16 bits: the high byte
    assert_eq!(
        one("/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 16", &[0x80, 0x00]).2,
        [128, 128, 128]
    );
    // indexed over RGB, 4 bits, the palette a hex string
    let (_, _, rgb) = one(
        "/Width 2 /Height 1 /ColorSpace [/Indexed /DeviceRGB 1 <FF000000FF00>] /BitsPerComponent 4",
        &[0x10],
    );
    assert_eq!(rgb, [0, 255, 0, 255, 0, 0]);
    // ICC-based by its component count (the profile is an indirect stream)
    let file = {
        let mut p = Pdf::new();
        let catalog = p.reserve();
        let parent = p.reserve();
        let icc = p.add(stream("/N 1", b"profile"));
        let content = p.add(stream("", DRAW));
        let im = p.add(image(
            &format!("/Width 1 /Height 1 /ColorSpace [/ICCBased {icc} 0 R] /BitsPerComponent 8"),
            &[42],
        ));
        let page = p.add(format!(
            "<< /Type /Page /Parent {parent} 0 R /Contents {content} 0 R /Resources << /XObject << /Im1 {im} 0 R >> >> >>"
        ));
        p.set(parent, format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"));
        p.set(catalog, format!("<< /Type /Catalog /Pages {parent} 0 R >>"));
        p.table(catalog, "")
    };
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap();
    assert_eq!(pixels(&e.images[0].bytes).2, [42, 42, 42]);
    // a colour space that is not converted is named
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![image("/Width 1 /Height 1 /ColorSpace [/Separation /Gold /DeviceCMYK 0 0 R] /BitsPerComponent 8", &[1])],
    }]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap_err();
    assert!(e.to_string().contains("the Separation colour space"), "{e}");
}

#[test]
fn a_bitmap_past_the_media_limits_is_reduced_by_a_whole_factor() {
    // 4x4 grey: rows of 0, 100, 200, 40 ...
    let data: Vec<u8> = (0..16).map(|i| (i * 10) as u8).collect();
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![image("/Width 4 /Height 4 /ColorSpace /DeviceGray /BitsPerComponent 8", &data)],
    }]);
    let small = ImageLimits {
        max_pixels: 4,
        ..lim()
    };
    let e = extract(&file, &Limits::default(), Some(&small)).unwrap();
    let (w, h, rgb) = pixels(&e.images[0].bytes);
    assert_eq!((w, h), (2, 2));
    // the mean of each 2x2 block, rounded
    let grey: Vec<u8> = rgb.chunks(3).map(|p| p[0]).collect();
    let mean = |a: u32, b: u32, c: u32, d: u32| ((a + b + c + d + 2) / 4) as u8;
    assert_eq!(grey, [mean(0, 10, 40, 50), mean(20, 30, 60, 70), mean(80, 90, 120, 130), mean(100, 110, 140, 150)]);
    // the file limit counts too: 3 bytes a pixel and the header
    let bytes = ImageLimits {
        max_bytes: 32 + 3 * 4,
        ..lim()
    };
    let e = extract(&file, &Limits::default(), Some(&bytes)).unwrap();
    assert_eq!(pixels(&e.images[0].bytes).0, 2);
}

#[test]
fn page_images_are_bounded() {
    let grey = || image("/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8", &[7]);
    let pages: Vec<PageSpec> = (0..3)
        .map(|_| PageSpec {
            content: DRAW,
            images: vec![grey()],
        })
        .collect();
    let file = scan(&pages);
    let two = ImageLimits {
        max_items: 2,
        ..lim()
    };
    let e = extract(&file, &Limits::default(), Some(&two)).unwrap_err();
    assert_eq!(
        e.to_string(),
        "the PDF is too large: its scanned pages give more than 2 images, the most one request may hold"
    );
    // beside a page of text the PDF is still read: the page past the limit says so
    let mut pages = pages;
    pages.push(PageSpec {
        content: b"BT /F1 12 Tf 72 700 Td (Typed) Tj ET",
        images: Vec::new(),
    });
    let e = extract(&scan(&pages), &Limits::default(), Some(&two)).unwrap();
    assert_eq!(e.images.len(), 2);
    assert_eq!(e.skipped, [(3, "one request may hold 2 images".to_string())]);
    assert!(e.text().contains("[an image of this page was not read: one request may hold 2 images]"));
    assert!(e.text().contains("Typed"));
    // data shorter than half the rows: not read
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![image("/Width 1 /Height 5 /ColorSpace /DeviceGray /BitsPerComponent 8", &[1, 2])],
    }]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap_err();
    assert!(e.to_string().contains("data hold 2 of its 5 rows"), "{e}");
    // a size from the file past every image is refused before it is used
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![image("/Width 99999999 /Height 99999999 /ColorSpace /DeviceGray /BitsPerComponent 8", &[1])],
    }]);
    let e = extract(&file, &Limits::default(), Some(&lim())).unwrap_err();
    assert!(e.to_string().contains("an image of 99999999x99999999 pixels"), "{e}");
    // the bitmap made is charged to the decode budget
    let big = scan(&[PageSpec {
        content: DRAW,
        images: vec![image(
            "/Width 100 /Height 100 /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
            &zlib_stored(&[9; 10_000]),
        )],
    }]);
    let tight = Limits {
        max_decoded: 25_000,
        ..Limits::default()
    };
    let e = extract(&big, &tight, Some(&lim())).unwrap_err();
    assert!(matches!(e, Fail::TooLarge(_)), "{e:?}");
}

#[test]
fn every_truncation_of_a_scan_ends_in_a_result() {
    let grey = image(
        "/Width 3 /Height 2 /ColorSpace [/Indexed /DeviceRGB 1 <FF000000FF00>] /BitsPerComponent 8 /Filter /FlateDecode",
        &zlib_stored(&[0, 1, 0, 1, 0, 1]),
    );
    let file = scan(&[PageSpec {
        content: DRAW,
        images: vec![grey],
    }]);
    for n in 0..file.len() {
        let _ = extract(&file[..n], &Limits::default(), Some(&lim()));
    }
}
