use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
};

fn main() -> std::io::Result<()> {
    let port = std::env::args()
        .skip_while(|argument| argument != "--port")
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .expect("fixture requires --port");
    for connection in TcpListener::bind(("127.0.0.1", port))?.incoming() {
        if let Ok(mut stream) = connection {
            let _ = respond(&mut stream);
        }
    }
    Ok(())
}

fn respond(stream: &mut TcpStream) -> std::io::Result<()> {
    let mut request = BufReader::new(stream);
    let mut line = String::new();
    request.read_line(&mut line)?;
    let path = line
        .split_whitespace()
        .nth(1)
        .unwrap_or_default()
        .to_owned();
    let mut length = 0;
    loop {
        line.clear();
        if request.read_line(&mut line)? == 0 || line == "\r\n" {
            break;
        }
        if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            length = value.trim().parse::<usize>().unwrap_or(0);
        }
    }
    let mut body = vec![0; length.min(1_048_576)];
    request.read_exact(&mut body)?;
    let (status, content_type, payload) = match path.as_str() {
        "/health" => ("200 OK", "application/json", r#"{"status":"ok"}"#),
        "/v1/chat/completions" => (
            "200 OK",
            "text/event-stream",
            concat!(
                "data: ",
                r#"{"choices":[{"index":0,"delta":{"content":"docker-worker-ok"},"finish_reason":null}]}"#,
                "\n\n",
                "data: ",
                r#"{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":3,"total_tokens":8}}"#,
                "\n\n",
                "data: [DONE]\n\n",
            ),
        ),
        _ => ("404 Not Found", "application/json", "{}"),
    };
    write!(
        request.get_mut(),
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
}
