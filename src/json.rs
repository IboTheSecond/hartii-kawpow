//! Tiny JSON reader (enough for stratum and RPC) and string escaper. No crates.
#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}
impl Json {
    pub fn get(&self, k: &str) -> Option<&Json> {
        if let Json::Obj(v) = self { v.iter().find(|(n, _)| n == k).map(|(_, v)| v) } else { None }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&Vec<Json>> {
        if let Json::Arr(a) = self { Some(a) } else { None }
    }
    pub fn as_f64(&self) -> Option<f64> {
        if let Json::Num(n) = self { Some(*n) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Json::Bool(b) = self { Some(*b) } else { None }
    }
}

pub fn escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

pub const MAX_DEPTH: usize = 32;

/// Strip ASCII/Unicode control characters (including newlines, carriage returns, ESC/CSI) from untrusted strings before terminal logging.
pub fn sanitize_terminal(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_control() {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    out
}

pub fn parse(s: &str) -> Result<Json, String> {
    let b = s.as_bytes();
    let mut p = 0usize;
    let v = value(b, &mut p, 0)?;
    ws(b, &mut p);
    if p != b.len() {
        return Err("trailing characters".into());
    }
    Ok(v)
}
fn ws(b: &[u8], p: &mut usize) {
    while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\n' | b'\r') {
        *p += 1;
    }
}
fn value(b: &[u8], p: &mut usize, depth: usize) -> Result<Json, String> {
    ws(b, p);
    if *p >= b.len() {
        return Err("unexpected end".into());
    }
    match b[*p] {
        b'n' => lit(b, p, "null", Json::Null),
        b't' => lit(b, p, "true", Json::Bool(true)),
        b'f' => lit(b, p, "false", Json::Bool(false)),
        b'"' => Ok(Json::Str(string(b, p)?)),
        b'[' => {
            if depth >= MAX_DEPTH {
                return Err("JSON nesting too deep".into());
            }
            *p += 1;
            let mut v = vec![];
            ws(b, p);
            if b.get(*p) == Some(&b']') {
                *p += 1;
                return Ok(Json::Arr(v));
            }
            loop {
                v.push(value(b, p, depth + 1)?);
                ws(b, p);
                match b.get(*p) {
                    Some(b',') => *p += 1,
                    Some(b']') => {
                        *p += 1;
                        return Ok(Json::Arr(v));
                    }
                    _ => return Err("bad array".into()),
                }
            }
        }
        b'{' => {
            if depth >= MAX_DEPTH {
                return Err("JSON nesting too deep".into());
            }
            *p += 1;
            let mut v = vec![];
            ws(b, p);
            if b.get(*p) == Some(&b'}') {
                *p += 1;
                return Ok(Json::Obj(v));
            }
            loop {
                ws(b, p);
                let k = string(b, p)?;
                ws(b, p);
                if b.get(*p) != Some(&b':') {
                    return Err("expected :".into());
                }
                *p += 1;
                v.push((k, value(b, p, depth + 1)?));
                ws(b, p);
                match b.get(*p) {
                    Some(b',') => *p += 1,
                    Some(b'}') => {
                        *p += 1;
                        return Ok(Json::Obj(v));
                    }
                    _ => return Err("bad object".into()),
                }
            }
        }
        _ => {
            let st = *p;
            while *p < b.len() && matches!(b[*p], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                *p += 1;
            }
            std::str::from_utf8(&b[st..*p]).unwrap().parse::<f64>().map(Json::Num).map_err(|_| "bad number".to_string())
        }
    }
}
fn lit(b: &[u8], p: &mut usize, w: &str, v: Json) -> Result<Json, String> {
    if b[*p..].starts_with(w.as_bytes()) {
        *p += w.len();
        Ok(v)
    } else {
        Err("bad literal".into())
    }
}
fn string(b: &[u8], p: &mut usize) -> Result<String, String> {
    if b.get(*p) != Some(&b'"') {
        return Err("expected string".into());
    }
    *p += 1;
    let mut out: Vec<u8> = vec![];
    while *p < b.len() {
        match b[*p] {
            b'"' => {
                *p += 1;
                return String::from_utf8(out).map_err(|_| "bad utf8".to_string());
            }
            b'\\' => {
                *p += 1;
                match b.get(*p) {
                    Some(b'n') => out.push(b'\n'),
                    Some(b'r') => out.push(b'\r'),
                    Some(b't') => out.push(b'\t'),
                    Some(b'b') => out.push(8),
                    Some(b'f') => out.push(12),
                    Some(b'u') => {
                        let h = std::str::from_utf8(b.get(*p + 1..*p + 5).ok_or("bad \\u")?).map_err(|_| "bad \\u")?;
                        let c = u32::from_str_radix(h, 16).map_err(|_| "bad \\u")?;
                        let ch = char::from_u32(c).unwrap_or('?');
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        *p += 4;
                    }
                    Some(&c) => out.push(c),
                    None => return Err("bad escape".into()),
                }
                *p += 1;
            }
            c => {
                out.push(c);
                *p += 1;
            }
        }
    }
    Err("unterminated string".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stratum_line() {
        let j = parse(r#"{"id":null,"method":"mining.notify","params":["a","00ff",true,4669902,"1b0aae4a"]}"#).unwrap();
        assert_eq!(j.get("method").unwrap().as_str(), Some("mining.notify"));
        let p = j.get("params").unwrap().as_arr().unwrap();
        assert_eq!(p[3].as_f64(), Some(4669902.0));
        assert_eq!(p[2].as_bool(), Some(true));
        assert_eq!(escape("a\"b\n"), "\"a\\\"b\\n\"");
    }
    #[test]
    fn rejects_excessive_nesting_depth() {
        let ok_nested = format!("{}1{}", "[".repeat(16), "]".repeat(16));
        assert!(parse(&ok_nested).is_ok());
        let too_deep_arr = format!("{}1{}", "[".repeat(64), "]".repeat(64));
        assert!(parse(&too_deep_arr).is_err(), "64-deep array must exceed recursion limit");
        let mut too_deep_obj = String::new();
        for _ in 0..40 {
            too_deep_obj.push_str("{\"a\":");
        }
        too_deep_obj.push('1');
        for _ in 0..40 {
            too_deep_obj.push('}');
        }
        assert!(parse(&too_deep_obj).is_err(), "40-deep object must exceed recursion limit");
    }
    #[test]
    fn sanitize_terminal_strips_controls_and_escapes() {
        let raw = "Low diff\n25.000 MH/s\rshare accepted\x1b[2J\x7f\u{009b}31m";
        let clean = sanitize_terminal(raw);
        assert!(!clean.contains('\n') && !clean.contains('\r'), "newlines must be stripped: {:?}", clean);
        assert!(!clean.contains('\x1b') && !clean.contains('\u{009b}'), "ANSI escapes must be stripped: {:?}", clean);
        assert!(!clean.chars().any(|c| c.is_control()), "all control chars must be stripped: {:?}", clean);
        assert!(clean.contains("Low diff"));
    }
}
