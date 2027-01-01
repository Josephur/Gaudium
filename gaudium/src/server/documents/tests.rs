//! Tests of documents in requests and of their budgets.

use super::*;
use crate::json::parse_json;

/// A small PDF without an xref table (the reader rebuilds it by a scan).
fn pdf(text: &str) -> Vec<u8> {
    let content = if text.is_empty() {
        String::new()
    } else {
        format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET")
    };
    format!(
        "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
         2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n\
         3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n\
         4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n\
         5 0 obj << /Length {} >>\nstream\n{content}\nendstream endobj\n\
         trailer << /Root 1 0 R >>\n%%EOF\n",
        content.len()
    )
    .into_bytes()
}

/// A small PDF whose page draws a form showing 1,000 letters `draws` times.
fn pdf_drawn(draws: usize) -> Vec<u8> {
    let form = format!("BT /F1 12 Tf 0 0 Td ({}) Tj ET", "A".repeat(1000));
    let content = "q /X1 Do Q\n".repeat(draws);
    format!(
        "%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
         2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n\
         3 0 obj << /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> /XObject << /X1 6 0 R >> >> /Contents 5 0 R >> endobj\n\
         4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n\
         5 0 obj << /Length {} >>\nstream\n{content}\nendstream endobj\n\
         6 0 obj << /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length {} >>\nstream\n{form}\nendstream endobj\n\
         trailer << /Root 1 0 R >>\n%%EOF\n",
        content.len(),
        form.len()
    )
    .into_bytes()
}

use crate::base64::encode as b64;

fn ctx() -> Ctx<'static> {
    Ctx {
        limits: pdf::Limits::default(),
        fetch: None,
        page_images: None,
    }
}

fn messages_body(block: &str) -> JsonValue {
    parse_json(&format!(
        "{{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{block},{{\"type\":\"text\",\"text\":\"Summarise it.\"}}]}}]}}"
    ))
    .unwrap()
}

#[test]
fn a_requests_budgets_go_to_the_last_user_message_and_then_to_the_newest() {
    assert_eq!(newest_first(4, Some(2)), [(2, true), (3, false), (1, false), (0, false)]);
    assert_eq!(newest_first(2, None), [(0, true), (1, true)]);
    // one text file per message, two per request: the oldest does not fit
    let file = |c: char| format!("data:text/plain;base64,{}", b64(c.to_string().repeat(40).as_bytes()));
    let msgs: Vec<String> = "abc".chars().map(|c| format!(r#"{{"role":"user","content":[{{"type":"file","file":{{"filename":"{c}.txt","file_data":"{}"}}}}]}}"#, file(c))).collect();
    let mut body = parse_json(&format!(r#"{{"messages":[{}]}}"#, msgs.join(","))).unwrap();
    let mut c = ctx();
    c.limits.max_docs = 2;
    let told = expand_chat(&mut body, &c).unwrap();
    assert_eq!(told.len(), 1, "{told:?}");
    let text = body.dump();
    assert!(text.contains(&"b".repeat(40)) && text.contains(&"c".repeat(40)), "{text}");
    assert!(text.contains("a.txt") && !text.contains(&"a".repeat(40)), "{text}");
}

#[test]
fn a_pdf_document_block_becomes_its_text() {
    let block = format!(
        "{{\"type\":\"document\",\"title\":\"Report\",\"context\":\"From the archive\",\"citations\":{{\"enabled\":true}},\"source\":{{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"{}\"}}}}",
        b64(&pdf("Hello PDF"))
    );
    let mut body = messages_body(&block);
    let ignored = expand_messages(&mut body, &ctx()).unwrap();
    assert_eq!(
        ignored,
        vec!["messages.0.content.0.citations (citations are not served)"]
    );
    let t = super::super::anthropic::translate(&body).unwrap();
    let chat = t.chat.dump();
    assert!(
        chat.contains(
            "Report\\n\\nFrom the archive\\n\\n--- Page 1 ---\\nHello PDF\\nSummarise it."
        ),
        "{chat}"
    );
}

#[test]
fn documents_in_tool_results_and_urls() {
    let block = format!(
        "{{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":[{{\"type\":\"document\",\"source\":{{\"type\":\"url\",\"url\":\"https://docs.example/a.pdf\"}}}}]}}"
    );
    // no fetch: left out (a tool's result is not the user's to correct), and the client is told
    // what to do instead
    let mut body = messages_body(&block);
    let e = expand_messages(&mut body, &ctx()).unwrap().concat();
    assert!(e.starts_with("file (left out: messages.0.content.0.content.0.source:"), "{e}");
    assert!(body.dump().contains("[A file is not shown"), "{}", body.dump());
    assert!(e.contains("--mcp-proxy") && e.contains("base64"), "{e}");
    // with a fetch: the fetched PDF's text, and the fetch gets the PDF size limit
    let bytes = pdf("Fetched");
    let fetch = |url: &str, max: u64| {
        assert_eq!(url, "https://docs.example/a.pdf");
        assert_eq!(max, pdf::Limits::default().max_bytes);
        Ok((bytes.clone(), Some("application/pdf".to_string())))
    };
    let c = Ctx {
        limits: pdf::Limits::default(),
        fetch: Some(&fetch),
        page_images: None,
    };
    let mut body = messages_body(&block);
    expand_messages(&mut body, &c).unwrap();
    assert!(
        body.dump().contains("--- Page 1 ---\\nFetched"),
        "{}",
        body.dump()
    );
    // a fetch that fails carries its reason
    let failing = |_: &str, _: u64| Err("the document url was refused: not listed".to_string());
    let c = Ctx {
        limits: pdf::Limits::default(),
        fetch: Some(&failing),
        page_images: None,
    };
    let e = expand_messages(&mut messages_body(&block), &c).unwrap().concat();
    assert!(e.contains("not listed"), "{e}");
}

#[test]
fn pdfs_without_text_and_other_binaries_are_refused() {
    let block = format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"{}\"}}}}",
        b64(&pdf(""))
    );
    let e = expand_messages(&mut messages_body(&block), &ctx()).unwrap_err();
    assert!(e.contains("text layer is empty"), "{e}");
    let small = pdf::Limits {
        max_bytes: 10,
        ..pdf::Limits::default()
    };
    let block = format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"{}\"}}}}",
        b64(&pdf("x"))
    );
    let c = Ctx {
        limits: small,
        fetch: None,
        page_images: None,
    };
    let e = expand_messages(&mut messages_body(&block), &c).unwrap_err();
    assert!(e.contains("--pdf-max-mb"), "{e}");
    // a type the server cannot read stays for the translation to refuse
    let block = "{\"type\":\"document\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/msword\",\"data\":\"AAAA\"}}";
    let mut body = messages_body(block);
    expand_messages(&mut body, &ctx()).unwrap();
    let e = super::super::anthropic::translate(&body).unwrap_err();
    assert!(
        e.contains("application/msword documents are not supported"),
        "{e}"
    );
    let e = expand_messages(
        &mut messages_body(&block.replace("AAAA", "!!")).clone(),
        &ctx(),
    );
    assert!(e.is_ok()); // left alone: not a PDF
}

/// A chat request with `n` file parts, each the data URL `data`.
fn chat_files(n: usize, data: &str) -> JsonValue {
    let part = format!("{{\"type\":\"file\",\"file\":{{\"file_data\":\"{data}\"}}}}");
    parse_json(&format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":[{}]}}]}}",
        vec![part; n].join(",")
    ))
    .unwrap()
}

#[test]
fn the_documents_of_a_request_share_one_budget() {
    // Codex repro: every document had fresh budgets, so many PDFs that each fit added up
    // without a bound. Now they are counted together: the documents a request carries...
    let one = format!("data:application/pdf;base64,{}", b64(&pdf("Small PDF")));
    expand_chat(&mut chat_files(100, &one), &ctx()).unwrap();
    let e = expand_chat(&mut chat_files(101, &one), &ctx()).unwrap_err();
    assert_eq!(
        e,
        "messages[0].content[100].file: the request's documents are too large together: there are more than 100 documents (--pdf-max-docs)"
    );
    // ... the bytes of text they keep (each one under its own text cap) ...
    let words = "word ".repeat(400);
    let text = format!("--- Page 1 ---\n{}\n", words.trim()).len() as u64;
    let longer = format!("data:application/pdf;base64,{}", b64(&pdf(&words)));
    let c = Ctx {
        limits: pdf::Limits {
            max_decoded: 16_384,
            ..pdf::Limits::default()
        },
        fetch: None,
        page_images: None,
    };
    let fit = (16_384 / text) as usize;
    assert_eq!(fit, 8);
    expand_chat(&mut chat_files(fit, &longer), &c).unwrap();
    let e = expand_chat(&mut chat_files(fit + 1, &longer), &c).unwrap_err();
    assert!(
        e.starts_with(&format!("messages[0].content[{fit}].file: "))
            && e.ends_with("their text is more than 16384 bytes (--pdf-max-inflate-mb)"),
        "{e}"
    );
    // ... and the heap the expansion holds across them: small PDFs whose text is large (a
    // form drawn 200 times), each far under the heap cap on its own
    let c = Ctx {
        limits: pdf::Limits {
            max_heap: 1 << 20,
            ..pdf::Limits::default()
        },
        fetch: None,
        page_images: None,
    };
    let drawn = pdf_drawn(200);
    assert!(drawn.len() < 4096, "{}", drawn.len());
    let big = format!("data:application/pdf;base64,{}", b64(&drawn));
    let mut two = chat_files(2, &big);
    expand_chat(&mut two, &c).unwrap();
    assert!(two.dump().len() > 400_000);
    let e = expand_chat(&mut chat_files(8, &big), &c).unwrap_err();
    assert!(
        e.contains("more than 1048576 bytes of memory (--pdf-max-heap-mb)")
            && (e.contains("the request's documents") || e.contains("they hold")),
        "{e}"
    );
    // the Messages expansion is charged the same way
    let block = format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"base64\",\"media_type\":\"application/pdf\",\"data\":\"{}\"}}}}",
        b64(&pdf("Small PDF"))
    );
    let body = |n: usize| {
        parse_json(&format!(
            "{{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{}]}}]}}",
            vec![block.clone(); n].join(",")
        ))
        .unwrap()
    };
    expand_messages(&mut body(100), &ctx()).unwrap();
    let e = expand_messages(&mut body(101), &ctx()).unwrap_err();
    assert!(
        e.starts_with("messages.0.content.100: ") && e.ends_with("(--pdf-max-docs)"),
        "{e}"
    );
    assert_eq!(crate::heap_meter::reading(), None);
}

#[test]
fn releasing_the_request_body_does_not_hide_the_text_kept() {
    // Codex repro (#136): each file part's base64 string was allocated before the
    // expansion started counting; freeing it as the part became text took its size from
    // the count, so twenty 128 KiB text files kept 2,621,440 bytes under a 1 MiB cap
    let c = Ctx {
        limits: pdf::Limits {
            max_heap: 1 << 20,
            ..pdf::Limits::default()
        },
        fetch: None,
        page_images: None,
    };
    let text = "x".repeat(128 << 10);
    let one = format!("data:text/plain;base64,{}", b64(text.as_bytes()));
    let mut body = chat_files(20, &one);
    let e = expand_chat(&mut body, &c).unwrap_err();
    assert!(
        e.contains("they hold more than 1048576 bytes of memory (--pdf-max-heap-mb)"),
        "{e}"
    );
    // under the cap they are read
    let mut body = chat_files(4, &one);
    expand_chat(&mut body, &c).unwrap();
    assert!(body.dump().len() > 4 * (128 << 10));
    assert_eq!(crate::heap_meter::reading(), None);
}

#[test]
fn chat_file_parts_become_text() {
    let body = |data: &str| {
        parse_json(&format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"file\",\"file\":{{\"filename\":\"notes.pdf\",\"file_data\":\"{data}\"}}}},{{\"type\":\"text\",\"text\":\"What does it say?\"}}]}}]}}"
        ))
        .unwrap()
    };
    let mut b = body(&format!(
        "data:application/pdf;base64,{}",
        b64(&pdf("Chat PDF"))
    ));
    expand_chat(&mut b, &ctx()).unwrap();
    let part = &b.get("messages").unwrap().as_array().unwrap()[0]
        .get("content")
        .unwrap()
        .as_array()
        .unwrap()[0];
    assert_eq!(part.get("type").and_then(JsonValue::as_str), Some("text"));
    assert_eq!(
        part.get("text").and_then(JsonValue::as_str),
        Some("notes.pdf\n\n--- Page 1 ---\nChat PDF\n")
    );
    // plain text files, and bare base64 PDFs
    let mut b = body(&format!("data:text/plain;base64,{}", b64(b"just text")));
    expand_chat(&mut b, &ctx()).unwrap();
    assert!(
        b.dump().contains("notes.pdf\\n\\njust text"),
        "{}",
        b.dump()
    );
    let mut b = body(&b64(&pdf("Bare")));
    expand_chat(&mut b, &ctx()).unwrap();
    assert!(b.dump().contains("Bare"), "{}", b.dump());
    // refusals name the part
    let e = expand_chat(&mut body("data:application/pdf,notbase64"), &ctx()).unwrap_err();
    assert!(
        e.starts_with("messages[0].content[0].file.file_data"),
        "{e}"
    );
    let e = expand_chat(&mut body("data:image/png;base64,AAAA"), &ctx()).unwrap_err();
    assert!(e.contains("image/png documents are not supported"), "{e}");
    // a part that names an uploaded file is left for the renderer
    let mut b = parse_json(
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"file\",\"file\":{\"file_id\":\"file-1\"}}]}]}",
    )
    .unwrap();
    let before = b.dump();
    expand_chat(&mut b, &ctx()).unwrap();
    assert_eq!(b.dump(), before);
}

/// Text that mentions the PDF header in its first 1,024 bytes.
const MENTIONS_PDF: &str = "PDF files start with %PDF-1.7 and end with %%EOF.";

#[test]
fn an_explicit_media_type_is_honoured_and_only_generic_ones_are_sniffed() {
    assert_eq!(read_as("application/pdf"), Read::Pdf);
    assert_eq!(read_as(" Application/PDF; x=1"), Read::Pdf);
    assert_eq!(read_as("text/plain"), Read::Text);
    assert_eq!(read_as("text/markdown; charset=utf-8"), Read::Text);
    assert_eq!(read_as("application/json"), Read::Text);
    assert_eq!(read_as(""), Read::Sniff);
    assert_eq!(read_as("application/octet-stream"), Read::Sniff);
    assert_eq!(read_as("image/png"), Read::Other);
    // Codex repro (#136): a text/plain file that mentions `%PDF-` was read as a PDF and
    // refused (`no document catalog`); it is text
    let one = format!("data:text/plain;base64,{}", b64(MENTIONS_PDF.as_bytes()));
    let mut b = chat_files(1, &one);
    expand_chat(&mut b, &ctx()).unwrap();
    assert!(
        b.dump().contains("start with %PDF-1.7 and end"),
        "{}",
        b.dump()
    );
    let one = format!(
        "data:text/plain;charset=utf-8;base64,{}",
        b64(MENTIONS_PDF.as_bytes())
    );
    expand_chat(&mut chat_files(1, &one), &ctx()).unwrap();
    // a type that names nothing is sniffed: a PDF, else UTF-8 text
    let mut junk = b"\x00\x01 leading bytes\n".to_vec();
    junk.extend(pdf("Sniffed PDF"));
    let one = format!("data:application/octet-stream;base64,{}", b64(&junk));
    let mut b = chat_files(1, &one);
    expand_chat(&mut b, &ctx()).unwrap();
    assert!(
        b.dump().contains("--- Page 1 ---\\nSniffed PDF"),
        "{}",
        b.dump()
    );
    let one = format!("data:application/octet-stream;base64,{}", b64(b"plain"));
    let mut b = chat_files(1, &one);
    expand_chat(&mut b, &ctx()).unwrap();
    assert!(b.dump().contains("\"text\":\"plain\""), "{}", b.dump());
    // an explicit PDF is read as one, an explicit other type is not sniffed
    let one = format!(
        "data:application/pdf;base64,{}",
        b64(MENTIONS_PDF.as_bytes())
    );
    let e = expand_chat(&mut chat_files(1, &one), &ctx()).unwrap_err();
    assert!(e.contains("damaged or not supported"), "{e}");
    let one = format!("data:image/png;base64,{}", b64(&pdf("Not sniffed")));
    let e = expand_chat(&mut chat_files(1, &one), &ctx()).unwrap_err();
    assert!(e.contains("image/png documents are not supported"), "{e}");
}

#[test]
fn messages_documents_honour_their_media_type() {
    // base64 text/plain that mentions `%PDF-` stays text (the translation decodes it)
    let block = format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"base64\",\"media_type\":\"text/plain\",\"data\":\"{}\"}}}}",
        b64(MENTIONS_PDF.as_bytes())
    );
    let mut body = messages_body(&block);
    expand_messages(&mut body, &ctx()).unwrap();
    let chat = super::super::anthropic::translate(&body)
        .unwrap()
        .chat
        .dump();
    assert!(chat.contains("start with %PDF-1.7 and end"), "{chat}");
    // base64 with a generic binary type: a PDF is read, anything else is left alone
    let block = format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"base64\",\"media_type\":\"application/octet-stream\",\"data\":\"{}\"}}}}",
        b64(&pdf("Generic PDF"))
    );
    let mut body = messages_body(&block);
    expand_messages(&mut body, &ctx()).unwrap();
    assert!(
        body.dump().contains("--- Page 1 ---\\nGeneric PDF"),
        "{}",
        body.dump()
    );
    let block = "{\"type\":\"document\",\"source\":{\"type\":\"base64\",\"media_type\":\"application/octet-stream\",\"data\":\"AAAA\"}}";
    let mut body = messages_body(block);
    let before = body.dump();
    expand_messages(&mut body, &ctx()).unwrap();
    assert_eq!(body.dump(), before);
    // url sources take the response's Content-Type
    let block = "{\"type\":\"document\",\"source\":{\"type\":\"url\",\"url\":\"https://docs.example/a\"}}";
    let fetched = |ctype: Option<&str>, bytes: Vec<u8>| {
        let fetch = move |_: &str, _: u64| Ok((bytes.clone(), ctype.map(str::to_string)));
        let c = Ctx {
            limits: pdf::Limits::default(),
            fetch: Some(&fetch),
            page_images: None,
        };
        let mut body = messages_body(block);
        expand_messages(&mut body, &c).map(|_| body.dump())
    };
    let t = fetched(Some("text/plain; charset=utf-8"), MENTIONS_PDF.into()).unwrap();
    assert!(t.contains("start with %PDF-1.7 and end"), "{t}");
    let t = fetched(Some("application/octet-stream"), pdf("Served PDF")).unwrap();
    assert!(t.contains("--- Page 1 ---\\nServed PDF"), "{t}");
    let t = fetched(None, pdf("Untyped PDF")).unwrap();
    assert!(t.contains("--- Page 1 ---\\nUntyped PDF"), "{t}");
    let t = fetched(Some("Application/PDF"), pdf("Typed PDF")).unwrap();
    assert!(t.contains("--- Page 1 ---\\nTyped PDF"), "{t}");
    let e = fetched(Some("text/html"), vec![0xff, 0xfe]).unwrap_err();
    assert!(e.contains("text/html document is not UTF-8 text"), "{e}");
}

/// Limits that let a request carry `docs` documents with `text` bytes of text together.
fn small(docs: u64, text: u64) -> Ctx<'static> {
    Ctx {
        limits: pdf::Limits {
            max_docs: docs,
            max_decoded: text,
            ..pdf::Limits::default()
        },
        fetch: None,
        page_images: None,
    }
}

/// A Messages request whose user turn holds `blocks`.
fn messages_blocks(blocks: &[String]) -> JsonValue {
    parse_json(&format!(
        "{{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{}]}}]}}",
        blocks.join(",")
    ))
    .unwrap()
}

fn text_b64_block(text: &str) -> String {
    format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"base64\",\"media_type\":\"text/plain\",\"data\":\"{}\"}}}}",
        b64(text.as_bytes())
    )
}

#[test]
fn text_documents_are_counted_with_the_request_on_every_api() {
    // Codex repro (#136, thread 4728998849): a Messages base64 text/plain document was
    // left for the translation, which decoded it after the request's budget was dropped:
    // `max_docs = 1` let two through, and their text was never charged
    let one = small(1, 1 << 20);
    let two = vec![text_b64_block("first"), text_b64_block("second")];
    expand_messages(&mut messages_blocks(&two[..1]), &one).unwrap();
    let e = expand_messages(&mut messages_blocks(&two), &one).unwrap_err();
    assert_eq!(
        e,
        "messages.0.content.1: the request's documents are too large together: there are more than 1 documents (--pdf-max-docs)"
    );
    // a document that carries its text counts too, whatever its source
    let inline = "{\"type\":\"document\",\"source\":{\"type\":\"text\",\"media_type\":\"text/plain\",\"data\":\"inline\"}}".to_string();
    let content = "{\"type\":\"document\",\"source\":{\"type\":\"content\",\"content\":[{\"type\":\"text\",\"text\":\"parts\"}]}}".to_string();
    let tool = format!(
        "{{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":[{}]}}",
        text_b64_block("in a tool result")
    );
    for pair in [
        [inline.clone(), content.clone()],
        [content.clone(), two[0].clone()],
        [two[0].clone(), tool.clone()],
    ] {
        // past the limit a tool's document is left out, any other refuses its message
        let e = match expand_messages(&mut messages_blocks(&pair), &one) {
            Err(e) => e,
            Ok(told) => {
                assert!(pair[1] == tool, "{pair:?}");
                told.concat().trim_end_matches(')').to_string() + ")"
            }
        };
        assert!(e.ends_with("(--pdf-max-docs)"), "{pair:?}: {e}");
        for b in pair {
            expand_messages(&mut messages_blocks(&[b]), &one).unwrap();
        }
    }
    // chat file parts and Responses input_file parts, as text files
    let data = format!("data:text/plain;base64,{}", b64(b"some text"));
    expand_chat(&mut chat_files(1, &data), &one).unwrap();
    let e = expand_chat(&mut chat_files(2, &data), &one).unwrap_err();
    assert!(
        e.starts_with("messages[0].content[1].file: ") && e.ends_with("(--pdf-max-docs)"),
        "{e}"
    );
    let responses = |n: usize| {
        let part = format!("{{\"type\":\"input_file\",\"file_data\":\"{data}\"}}");
        parse_json(&format!(
            "{{\"input\":[{{\"role\":\"user\",\"content\":[{}]}}]}}",
            vec![part; n].join(",")
        ))
        .unwrap()
    };
    expand_responses(&mut responses(1), &one).unwrap();
    let e = expand_responses(&mut responses(2), &one).unwrap_err();
    assert!(
        e.starts_with("input[0].content[1]: ") && e.ends_with("(--pdf-max-docs)"),
        "{e}"
    );
    assert_eq!(crate::heap_meter::reading(), None);
}

#[test]
fn the_text_of_text_documents_is_charged_together() {
    // two text documents of 600 bytes each: each fits 1,000 bytes, together they do not
    let c = small(100, 1000);
    let long = "y".repeat(600);
    let e = expand_messages(
        &mut messages_blocks(&[text_b64_block(&long), text_b64_block(&long)]),
        &c,
    )
    .unwrap_err();
    assert!(
        e.starts_with("messages.0.content.1: ")
            && e.ends_with("their text is more than 1000 bytes (--pdf-max-inflate-mb)"),
        "{e}"
    );
    expand_messages(&mut messages_blocks(&[text_b64_block(&long)]), &c).unwrap();
    // text sources and decoded ones share the budget
    let inline = format!(
        "{{\"type\":\"document\",\"source\":{{\"type\":\"text\",\"media_type\":\"text/plain\",\"data\":\"{long}\"}}}}"
    );
    let e = expand_messages(&mut messages_blocks(&[inline, text_b64_block(&long)]), &c)
        .unwrap_err();
    assert!(e.ends_with("(--pdf-max-inflate-mb)"), "{e}");
    let data = format!("data:text/plain;base64,{}", b64(long.as_bytes()));
    let e = expand_chat(&mut chat_files(2, &data), &c).unwrap_err();
    assert!(e.ends_with("(--pdf-max-inflate-mb)"), "{e}");
    expand_chat(&mut chat_files(1, &data), &c).unwrap();
    assert_eq!(crate::heap_meter::reading(), None);
}

#[test]
fn a_text_document_renders_as_its_text_source_did() {
    // a base64 text document now becomes a text source before the translation; what the
    // model reads is what the translation made of it before (title, context, citations
    // note, the text itself), the same as a text source with that text
    let text = "Line one.\nLine two, with \"quotes\" and %PDF-1.7 in it.";
    let wrap = |source: String| {
        format!(
            "{{\"type\":\"document\",\"title\":\"Memo\",\"context\":\"From HR\",\"citations\":{{\"enabled\":true}},\"source\":{source}}}"
        )
    };
    let by_b64 = wrap(format!(
        "{{\"type\":\"base64\",\"media_type\":\"text/plain\",\"data\":\"{}\"}}",
        b64(text.as_bytes())
    ));
    let by_text = wrap(format!(
        "{{\"type\":\"text\",\"media_type\":\"text/plain\",\"data\":{}}}",
        JsonValue::Str(text.to_string()).dump()
    ));
    let render = |block: &str| {
        let mut body = messages_body(block);
        let ignored = expand_messages(&mut body, &ctx()).unwrap();
        (ignored, super::super::anthropic::translate(&body).unwrap().chat.dump())
    };
    let (ignored, chat) = render(&by_b64);
    assert_eq!(
        ignored,
        vec!["messages.0.content.0.citations (citations are not served)"]
    );
    assert_eq!((ignored, chat.clone()), render(&by_text));
    assert!(
        chat.contains(&format!(
            "Memo\\n\\nFrom HR\\n\\n{}Summarise it.",
            JsonValue::Str(text.to_string()).dump().trim_matches('"')
        )),
        "{chat}"
    );
    // the translation decodes nothing: a base64 source it is handed is refused by type
    let mut body = messages_body(&by_b64);
    let e = super::super::anthropic::translate(&body).unwrap_err();
    assert!(e.contains("text/plain documents are not supported"), "{e}");
    expand_messages(&mut body, &ctx()).unwrap();
    assert!(super::super::anthropic::translate(&body).is_ok());
}
