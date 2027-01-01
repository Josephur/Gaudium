//! Tells a function with a body from a declaration, for the source checks that include this file.
use super::Tok;

/// Where the body starts of the function whose signature these tokens are, if it has one.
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
