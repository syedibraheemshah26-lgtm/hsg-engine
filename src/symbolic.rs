//! Deterministic symbolic trigger: arithmetic, comparisons, sorting, counting.
//!
//! When the prompt contains one of these patterns, the engine routes the
//! sub-expression to this evaluator instead of guessing statistically. The
//! result is exact by construction and is injected as a hypervector.

#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub enum SymbolicTrigger {
    Arithmetic { expr: String, result: String },
    Comparison { expr: String, result: bool },
    Sort { result: String },
    Count { result: String },
}

impl SymbolicTrigger {
    pub fn result_string(&self) -> String {
        match self {
            SymbolicTrigger::Arithmetic { result, .. } => result.clone(),
            SymbolicTrigger::Comparison { result, .. } => result.to_string(),
            SymbolicTrigger::Sort { result } => result.clone(),
            SymbolicTrigger::Count { result } => result.clone(),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            SymbolicTrigger::Arithmetic { .. } => "arithmetic",
            SymbolicTrigger::Comparison { .. } => "comparison",
            SymbolicTrigger::Sort { .. } => "sort",
            SymbolicTrigger::Count { .. } => "count",
        }
    }
}

/// Detect and evaluate a symbolic pattern in `prompt`. `None` means no
/// deterministic pattern applies, so the graph path handles it.
pub fn detect(prompt: &str) -> Option<SymbolicTrigger> {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Sorting / counting list patterns.
    if let Some(trig) = detect_sort_or_count(trimmed) {
        return Some(trig);
    }

    // Comparisons have priority over bare arithmetic so "2 + 2 > 3" compares.
    if let Some(trig) = detect_comparison(trimmed) {
        return Some(trig);
    }

    detect_arithmetic(trimmed)
}

fn detect_sort_or_count(s: &str) -> Option<SymbolicTrigger> {
    let lower = s.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("sort")
        .or_else(|| lower.strip_prefix("please sort"))
        .map(|r| r.trim_start_matches([':', ' ', ',']).trim());
    if let Some(rest) = rest {
        let nums = parse_number_list(rest);
        if nums.len() >= 2 {
            let mut sorted = nums;
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let out = sorted
                .iter()
                .map(|v| format_number(*v))
                .collect::<Vec<_>>()
                .join(", ");
            return Some(SymbolicTrigger::Sort { result: out });
        }
    }

    let rest = lower
        .strip_prefix("count")
        .or_else(|| lower.strip_prefix("how many"))
        .map(|r| r.trim_start_matches([':', ' ']).trim());
    if let Some(rest) = rest {
        // Count whitespace/comma separated items, or occurrences in quotes.
        let items: Vec<&str> = rest
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .collect();
        if items.len() >= 2 {
            return Some(SymbolicTrigger::Count {
                result: items.len().to_string(),
            });
        }
    }
    None
}

fn parse_number_list(s: &str) -> Vec<f64> {
    s.split(|c: char| c == ',' || c.is_whitespace())
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .collect()
}

fn detect_comparison(s: &str) -> Option<SymbolicTrigger> {
    for op in ["==", "!=", ">=", "<=", ">", "<"] {
        if let Some(pos) = s.find(op) {
            let lhs = extract_expr_before(&s[..pos]);
            let rhs_raw = &s[pos + op.len()..];
            let rhs = extract_expr_after(rhs_raw);
            if lhs.is_empty() || rhs.is_empty() {
                continue;
            }
            let (Ok(l), Ok(r)) = (eval_expr(&lhs), eval_expr(&rhs)) else {
                continue;
            };
            let result = match op {
                "==" => (l - r).abs() < 1e-9,
                "!=" => (l - r).abs() >= 1e-9,
                ">" => l > r,
                "<" => l < r,
                ">=" => l >= r,
                "<=" => l <= r,
                _ => unreachable!(),
            };
            return Some(SymbolicTrigger::Comparison {
                expr: format!("{lhs} {op} {rhs}"),
                result,
            });
        }
    }
    None
}

fn detect_arithmetic(s: &str) -> Option<SymbolicTrigger> {
    let expr = extract_arithmetic_window(s);
    if expr.is_empty() {
        return None;
    }
    let has_op = expr.contains('+')
        || expr.contains('-')
        || expr.contains('*')
        || expr.contains('/')
        || expr.contains('%');
    if !has_op {
        return None;
    }
    match eval_expr(&expr) {
        Ok(v) => Some(SymbolicTrigger::Arithmetic {
            expr: expr.clone(),
            result: format_number(v),
        }),
        Err(_) => None,
    }
}

/// Pull the right-most maximal arithmetic expression out of a sentence.
fn extract_arithmetic_window(s: &str) -> String {
    let bytes = s.as_bytes();
    let allowed = |b: u8| {
        b.is_ascii_digit()
            || matches!(b, b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b')' | b'.' | b' ' | b'\t')
    };
    let mut best = String::new();
    let mut run_start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if allowed(b) {
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(st) = run_start.take() {
            let candidate = s[st..i].trim();
            if candidate.bytes().any(|c| matches!(c, b'+' | b'-' | b'*' | b'/' | b'%'))
                && candidate.len() > best.len()
            {
                best = candidate.to_string();
            }
        }
    }
    if let Some(st) = run_start {
        let candidate = s[st..].trim();
        if candidate.bytes().any(|c| matches!(c, b'+' | b'-' | b'*' | b'/' | b'%'))
            && candidate.len() > best.len()
        {
            best = candidate.to_string();
        }
    }
    best
}

/// Operand before a comparison operator: may be a single literal or an
/// arithmetic expression (e.g. `2 + 2`).
fn extract_expr_before(s: &str) -> String {
    let s = s.trim();
    let bytes = s.as_bytes();
    let allowed = |b: u8| {
        b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b')' | b'.' | b' ')
    };
    let mut start = bytes.len();
    while start > 0 && allowed(bytes[start - 1]) {
        start -= 1;
    }
    s[start..].trim().to_string()
}

/// Operand after a comparison operator.
fn extract_expr_after(s: &str) -> String {
    let s = s.trim().trim_end_matches(['?', '.']);
    let bytes = s.as_bytes();
    let allowed = |b: u8| {
        b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'*' | b'/' | b'%' | b'(' | b')' | b'.' | b' ')
    };
    let mut end = 0;
    while end < bytes.len() && allowed(bytes[end]) {
        end += 1;
    }
    s[..end].trim().to_string()
}

/// Integer-or-decimal deterministic expression evaluator (recursive descent).
pub fn eval_expr(expr: &str) -> Result<f64, String> {
    let tokens = lex(expr)?;
    let mut parser = Parser { tokens, pos: 0 };
    let v = parser.parse_expr()?;
    if parser.pos != parser.tokens.len() {
        return Err("trailing tokens".into());
    }
    Ok(v)
}

#[derive(Clone, Copy, Debug)]
enum Tok {
    Num(f64),
    Op(char),
    LParen,
    RParen,
}

fn lex(expr: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let s: String = chars[start..i].iter().collect();
            let n: f64 = s.parse().map_err(|_| format!("bad number {s}"))?;
            out.push(Tok::Num(n));
        } else if "+-*/%".contains(c) {
            out.push(Tok::Op(c));
            i += 1;
        } else if c == '(' {
            out.push(Tok::LParen);
            i += 1;
        } else if c == ')' {
            out.push(Tok::RParen);
            i += 1;
        } else {
            return Err(format!("unexpected char {c}"));
        }
    }
    if out.is_empty() {
        return Err("empty".into());
    }
    Ok(out)
}

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        while let Some(Tok::Op(op @ ('+' | '-'))) = self.peek().copied() {
            self.pos += 1;
            let rhs = self.parse_term()?;
            lhs = if op == '+' { lhs + rhs } else { lhs - rhs };
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_factor()?;
        while let Some(Tok::Op(op @ ('*' | '/' | '%'))) = self.peek().copied() {
            self.pos += 1;
            let rhs = self.parse_factor()?;
            lhs = match op {
                '*' => lhs * rhs,
                '/' => {
                    if rhs == 0.0 {
                        return Err("division by zero".into());
                    }
                    lhs / rhs
                }
                '%' => {
                    if rhs == 0.0 {
                        return Err("modulo by zero".into());
                    }
                    lhs % rhs
                }
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_factor(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Tok::Num(n)) => {
                self.pos += 1;
                Ok(n)
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let v = self.parse_expr()?;
                match self.peek() {
                    Some(Tok::RParen) => {
                        self.pos += 1;
                        Ok(v)
                    }
                    _ => Err("missing )".into()),
                }
            }
            Some(Tok::Op('-')) => {
                self.pos += 1;
                Ok(-self.parse_factor()?)
            }
            Some(Tok::Op('+')) => {
                self.pos += 1;
                self.parse_factor()
            }
            other => Err(format!("unexpected token {other:?}")),
        }
    }
}

/// Format a numeric result without trailing `.0` noise.
pub fn format_number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{:.6}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_precedence_and_parentheses() {
        assert_eq!(eval_expr("2 + 2").unwrap(), 4.0);
        assert_eq!(eval_expr("2 + 3 * 4").unwrap(), 14.0);
        assert_eq!(eval_expr("(2 + 3) * 4").unwrap(), 20.0);
        assert_eq!(eval_expr("10 / 4").unwrap(), 2.5);
        assert_eq!(eval_expr("10 % 3").unwrap(), 1.0);
        assert_eq!(eval_expr("-5 + 8").unwrap(), 3.0);
    }

    #[test]
    fn detects_arithmetic_inside_sentence() {
        let t = detect("What is 12 * 7?").unwrap();
        assert_eq!(t.result_string(), "84");
        assert_eq!(t.kind(), "arithmetic");

        let t = detect("compute (3 + 4) * 5 please").unwrap();
        assert_eq!(t.result_string(), "35");
    }

    #[test]
    fn detects_comparisons() {
        assert_eq!(detect("5 > 3").unwrap().result_string(), "true");
        assert_eq!(detect("2 + 2 == 4").unwrap().result_string(), "true");
        assert_eq!(detect("9 != 10").unwrap().result_string(), "true");
        assert_eq!(detect("3 >= 8").unwrap().result_string(), "false");
    }

    #[test]
    fn detects_sort_and_count() {
        assert_eq!(detect("sort: 3, 1, 2").unwrap().result_string(), "1, 2, 3");
        assert_eq!(detect("count: a b a").unwrap().result_string(), "3");
    }

    #[test]
    fn plain_text_is_not_a_trigger() {
        assert!(detect("Alice owns a red car").is_none());
        assert!(detect("the cat sat").is_none());
        assert!(detect("").is_none());
    }
}
