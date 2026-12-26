//! Binary framed TCP/Unix-socket transport (`pair_transport.py`) and worker control
//! protocol (`worker_proto.py`).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{HwError, Result};

/// Protocol magic matching `worker_proto.MAGIC` (`'RTSV'`).
pub const MAGIC: u32 = 0x5254_5356;
/// Fixed header size of every framed transport message (bytes).
pub const FRAME_HEADER_LEN: usize = 12;
/// Maximum allowed frame payload length (16 MiB default cap).
pub const MAX_FRAME_PAYLOAD: u32 = 16 << 20;
/// Maximum JSON request header length (`worker_proto.MAX_HEADER`).
pub const MAX_REQUEST_HEADER: usize = 1 << 16;
/// Maximum output tokens per decision frame (`worker_proto.MAX_OUT`).
pub const MAX_DECISION_OUT: usize = 8;
/// Stop flag inside `DecisionFrame`.
pub const FLAG_STOP: i32 = 1;
/// Ready barrier marker emitted on worker stderr.
pub const READY_MARKER: &str = "RAPIDTT_READY";
/// Event JSON line prefix emitted on worker stderr.
pub const EVENT_PREFIX: &str = "RAPIDTT_EV ";
/// Release byte sequence sent after both ranks report `closed`.
pub const RELEASE_TOKEN: &[u8] = b"RELEASE\n";

/// Binary transport opcodes covering pair data flow, heartbeats, cancellation, and teardown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Opcode {
    Request = 1,
    Response = 2,
    Event = 3,
    Decision = 4,
    Heartbeat = 5,
    Pong = 6,
    Cancel = 7,
    Agree = 8,
    Shutdown = 9,
    Release = 10,
    Ready = 11,
    Error = 12,
}

impl Opcode {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Request),
            2 => Ok(Self::Response),
            3 => Ok(Self::Event),
            4 => Ok(Self::Decision),
            5 => Ok(Self::Heartbeat),
            6 => Ok(Self::Pong),
            7 => Ok(Self::Cancel),
            8 => Ok(Self::Agree),
            9 => Ok(Self::Shutdown),
            10 => Ok(Self::Release),
            11 => Ok(Self::Ready),
            12 => Ok(Self::Error),
            other => Err(HwError::Protocol(format!("unknown frame opcode {other}"))),
        }
    }
}

/// Length-prefixed binary frame carried over TCP or Unix domain sockets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub opcode: Opcode,
    pub flags: u8,
    pub payload: Vec<u8>,
}

impl Frame {
    /// Creates a frame with the given opcode and payload bytes.
    pub fn new(opcode: Opcode, payload: Vec<u8>) -> Result<Self> {
        if payload.len() > MAX_FRAME_PAYLOAD as usize {
            return Err(HwError::Protocol(format!(
                "frame payload {} exceeds limit {MAX_FRAME_PAYLOAD}",
                payload.len()
            )));
        }
        Ok(Self {
            opcode,
            flags: 0,
            payload,
        })
    }

    /// Creates a heartbeat ping frame.
    pub fn heartbeat(seq: u64) -> Self {
        Self {
            opcode: Opcode::Heartbeat,
            flags: 0,
            payload: seq.to_le_bytes().to_vec(),
        }
    }

    /// Creates a heartbeat pong response frame echoing `seq`.
    pub fn pong(seq: u64) -> Self {
        Self {
            opcode: Opcode::Pong,
            flags: 0,
            payload: seq.to_le_bytes().to_vec(),
        }
    }

    /// Creates a cancellation frame for `request_id`.
    pub fn cancel(request_id: &str) -> Result<Self> {
        validate_request_id(request_id)?;
        Self::new(Opcode::Cancel, request_id.as_bytes().to_vec())
    }

    /// Encodes header + payload into a single contiguous byte buffer.
    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.payload.len() > MAX_FRAME_PAYLOAD as usize {
            return Err(HwError::Protocol(format!(
                "frame payload {} exceeds limit {MAX_FRAME_PAYLOAD}",
                self.payload.len()
            )));
        }
        let mut out = Vec::with_capacity(FRAME_HEADER_LEN + self.payload.len());
        out.extend_from_slice(&MAGIC.to_le_bytes());
        out.push(self.opcode as u8);
        out.push(self.flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.payload);
        Ok(out)
    }

    /// Writes this frame to any `Write` stream and flushes it.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        let bytes = self.encode()?;
        writer.write_all(&bytes)?;
        writer.flush()?;
        Ok(())
    }

    /// Reads one length-prefixed frame from any `Read` stream.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        let mut hdr = [0u8; FRAME_HEADER_LEN];
        reader.read_exact(&mut hdr)?;
        let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        if magic != MAGIC {
            return Err(HwError::Protocol(format!(
                "invalid frame magic {magic:#010x}, expected {MAGIC:#010x}"
            )));
        }
        let opcode = Opcode::from_u8(hdr[4])?;
        let flags = hdr[5];
        let len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        if len > MAX_FRAME_PAYLOAD {
            return Err(HwError::Protocol(format!(
                "frame length {len} exceeds limit {MAX_FRAME_PAYLOAD}"
            )));
        }
        let mut payload = vec![0u8; len as usize];
        reader.read_exact(&mut payload)?;
        Ok(Self {
            opcode,
            flags,
            payload,
        })
    }
}

/// 16-word per-block decision frame matching `worker_proto.pack_decision`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionFrame {
    pub stop: bool,
    pub keep: usize,
    pub outs: Vec<i32>,
    pub counter: u32,
}

impl DecisionFrame {
    /// Serializes this decision into exactly 64 bytes (16 little-endian `i32` words).
    pub fn pack(&self) -> Result<[u8; 64]> {
        if self.outs.len() > MAX_DECISION_OUT || self.keep > MAX_DECISION_OUT {
            return Err(HwError::Protocol(
                "decision exceeds one block (max 8 tokens)".into(),
            ));
        }
        let mut words = [0i32; 16];
        words[0] = MAGIC as i32;
        words[1] = if self.stop { FLAG_STOP } else { 0 };
        words[2] = self.keep as i32;
        words[3] = self.outs.len() as i32;
        for (i, &tok) in self.outs.iter().enumerate() {
            words[4 + i] = tok;
        }
        words[12] = (self.counter & 0x7fff_ffff) as i32;
        let mut out = [0u8; 64];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    /// Parses and validates a 64-byte decision frame against `expected_counter` and `vocab`.
    pub fn unpack(bytes: &[u8], expected_counter: u32, vocab: usize) -> Result<Self> {
        if bytes.len() != 64 {
            return Err(HwError::Protocol(format!(
                "decision frame must be 64 bytes, got {}",
                bytes.len()
            )));
        }
        let mut words = [0i32; 16];
        for (i, w) in words.iter_mut().enumerate() {
            *w = i32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]);
        }
        if words[0] != MAGIC as i32 || words[12] != (expected_counter & 0x7fff_ffff) as i32 {
            return Err(HwError::Protocol("out-of-sequence decision frame".into()));
        }
        let keep = usize::try_from(words[2])
            .map_err(|_| HwError::Protocol("negative keep count".into()))?;
        let n = usize::try_from(words[3])
            .map_err(|_| HwError::Protocol("negative output count".into()))?;
        if n > MAX_DECISION_OUT || keep > MAX_DECISION_OUT {
            return Err(HwError::Protocol("invalid decision frame counts".into()));
        }
        let mut outs = Vec::with_capacity(n);
        for &tok in &words[4..4 + n] {
            if tok < 0 || (tok as usize) >= vocab {
                return Err(HwError::Protocol(format!(
                    "decision token {tok} outside vocabulary 0..{vocab}"
                )));
            }
            outs.push(tok);
        }
        Ok(Self {
            stop: (words[1] & FLAG_STOP) != 0,
            keep,
            outs,
            counter: expected_counter,
        })
    }
}

/// Validates worker request IDs against `[A-Za-z0-9_.:-]{1,96}`.
pub fn validate_request_id(id: &str) -> Result<()> {
    if id.is_empty() || id.len() > 96 {
        return Err(HwError::Protocol(format!(
            "request id length {} must be in 1..=96",
            id.len()
        )));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
    {
        return Err(HwError::Protocol(format!(
            "request id '{id}' contains disallowed characters"
        )));
    }
    Ok(())
}

/// JSON + int32 prompt request envelope matching `worker_proto.encode_request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestHeader {
    pub op: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub n: usize,
    pub sha: String,
}

/// Encodes a request envelope (`<json>\n<little-endian i32 prompt>`).
pub fn encode_request(op: &str, id: Option<&str>, prompt: &[i32]) -> Result<Vec<u8>> {
    if let Some(rid) = id {
        validate_request_id(rid)?;
    }
    let mut payload = Vec::with_capacity(prompt.len() * 4);
    for &tok in prompt {
        payload.extend_from_slice(&tok.to_le_bytes());
    }
    let header = RequestHeader {
        op: op.to_string(),
        id: id.map(str::to_string),
        n: prompt.len(),
        sha: sha256_hex(&payload),
    };
    let line = serde_json::to_vec(&header)?;
    if line.len() >= MAX_REQUEST_HEADER || line.contains(&b'\n') {
        return Err(HwError::Protocol("request header too large".into()));
    }
    let mut out = Vec::with_capacity(line.len() + 1 + payload.len());
    out.extend_from_slice(&line);
    out.push(b'\n');
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decodes and SHA-256 verifies a request envelope.
pub fn decode_request(bytes: &[u8]) -> Result<(RequestHeader, Vec<i32>)> {
    let nl = bytes
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| HwError::Protocol("missing request header newline".into()))?;
    if nl >= MAX_REQUEST_HEADER {
        return Err(HwError::Protocol("request header too large".into()));
    }
    let header: RequestHeader = serde_json::from_slice(&bytes[..nl])?;
    let payload = &bytes[nl + 1..];
    if payload.len() != header.n * 4 {
        return Err(HwError::Protocol(format!(
            "request payload size mismatch: expected {}, got {}",
            header.n * 4,
            payload.len()
        )));
    }
    if sha256_hex(payload) != header.sha {
        return Err(HwError::Protocol("request payload SHA-256 mismatch".into()));
    }
    let prompt = payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    Ok((header, prompt))
}

/// Parsed control-channel message from rank 1's FIFO or stderr.
#[derive(Debug, Clone, PartialEq)]
pub enum ControlLine {
    Ready,
    Stop(String),
    Event(serde_json::Value),
    RequestRecord(usize),
}

/// Formats a `stop <id>\n` control line.
pub fn format_stop_line(id: &str) -> Result<Vec<u8>> {
    validate_request_id(id)?;
    Ok(format!("stop {id}\n").into_bytes())
}

/// Formats a `req <n>\n<data>` record for rank 1's FIFO.
pub fn format_request_record(data: &[u8]) -> Vec<u8> {
    let prefix = format!("req {}\n", data.len());
    let mut out = Vec::with_capacity(prefix.len() + data.len());
    out.extend_from_slice(prefix.as_bytes());
    out.extend_from_slice(data);
    out
}

/// Formats a `RAPIDTT_EV <json>` stderr event line.
pub fn format_event_line(value: &serde_json::Value) -> Result<String> {
    Ok(format!("{EVENT_PREFIX}{}", serde_json::to_string(value)?))
}

/// Parses one stderr/control line emitted by a worker or frontend.
pub fn parse_control_line(line: &str) -> Result<Option<ControlLine>> {
    let trimmed = line.trim_end_matches(['\r', '\n']);
    if trimmed == READY_MARKER {
        return Ok(Some(ControlLine::Ready));
    }
    if let Some(rest) = trimmed.strip_prefix(EVENT_PREFIX) {
        let val: serde_json::Value = serde_json::from_str(rest)?;
        return Ok(Some(ControlLine::Event(val)));
    }
    if let Some(id) = trimmed.strip_prefix("stop ") {
        validate_request_id(id)?;
        return Ok(Some(ControlLine::Stop(id.to_string())));
    }
    if let Some(size_str) = trimmed.strip_prefix("req ") {
        let n: usize = size_str
            .parse()
            .map_err(|_| HwError::Protocol(format!("invalid req record size '{size_str}'")))?;
        return Ok(Some(ControlLine::RequestRecord(n)));
    }
    Ok(None)
}

/// Bidirectional framed stream over either TCP or Unix domain sockets.
pub struct FrameStream<S> {
    inner: S,
}

impl<S: Read + Write> FrameStream<S> {
    /// Wraps any `Read + Write` socket into a framed transport.
    pub fn new(inner: S) -> Self {
        Self { inner }
    }

    /// Sends one length-prefixed frame.
    pub fn send(&mut self, frame: &Frame) -> Result<()> {
        frame.write_to(&mut self.inner)
    }

    /// Receives one length-prefixed frame.
    pub fn recv(&mut self) -> Result<Frame> {
        Frame::read_from(&mut self.inner)
    }

    /// Sends a heartbeat ping and returns the echoed sequence from the peer pong.
    pub fn ping(&mut self, seq: u64) -> Result<u64> {
        self.send(&Frame::heartbeat(seq))?;
        let reply = self.recv()?;
        if reply.opcode != Opcode::Pong || reply.payload.len() != 8 {
            return Err(HwError::Protocol(format!(
                "expected Pong(8 bytes), got {:?}({} bytes)",
                reply.opcode,
                reply.payload.len()
            )));
        }
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&reply.payload);
        Ok(u64::from_le_bytes(arr))
    }

    /// Sends a cancel frame for `request_id`.
    pub fn send_cancel(&mut self, request_id: &str) -> Result<()> {
        self.send(&Frame::cancel(request_id)?)
    }

    /// Returns a reference to the underlying stream.
    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl FrameStream<TcpStream> {
    /// Connects a framed TCP stream with `TCP_NODELAY` enabled.
    pub fn connect_tcp<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        let stream = TcpStream::connect(addr)?;
        stream.set_nodelay(true)?;
        Ok(Self::new(stream))
    }

    /// Accepts one framed TCP client connection.
    pub fn accept_tcp(listener: &TcpListener) -> Result<Self> {
        let (stream, _) = listener.accept()?;
        stream.set_nodelay(true)?;
        Ok(Self::new(stream))
    }
}

impl FrameStream<UnixStream> {
    /// Connects a framed Unix domain socket stream.
    pub fn connect_unix(path: &Path) -> Result<Self> {
        Ok(Self::new(UnixStream::connect(path)?))
    }

    /// Accepts one framed Unix domain socket client connection.
    pub fn accept_unix(listener: &UnixListener) -> Result<Self> {
        let (stream, _) = listener.accept()?;
        Ok(Self::new(stream))
    }
}

/// Computes lowercase hex SHA-256 without external dependencies (FIPS 180-4).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, slot) in w[..16].iter_mut().enumerate() {
            *slot = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn sha256_matches_standard_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn tcp_loopback_framing_heartbeat_and_cancel() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            let mut s = FrameStream::accept_tcp(&listener).unwrap();
            let hb = s.recv().unwrap();
            assert_eq!(hb.opcode, Opcode::Heartbeat);
            let seq = u64::from_le_bytes(hb.payload.try_into().unwrap());
            s.send(&Frame::pong(seq)).unwrap();

            let req = s.recv().unwrap();
            assert_eq!(req.opcode, Opcode::Request);
            let (hdr, prompt) = decode_request(&req.payload).unwrap();
            assert_eq!(hdr.op, "generate");
            assert_eq!(prompt, vec![1, 2, 3, 4]);

            let cancel = s.recv().unwrap();
            assert_eq!(cancel.opcode, Opcode::Cancel);
            assert_eq!(std::str::from_utf8(&cancel.payload).unwrap(), "req-42");

            let dec = DecisionFrame {
                stop: true,
                keep: 2,
                outs: vec![10, 11],
                counter: 5,
            };
            s.send(&Frame::new(Opcode::Decision, dec.pack().unwrap().to_vec()).unwrap())
                .unwrap();
        });

        let mut client = FrameStream::connect_tcp(addr).unwrap();
        assert_eq!(client.ping(123).unwrap(), 123);

        let payload = encode_request("generate", Some("req-42"), &[1, 2, 3, 4]).unwrap();
        client
            .send(&Frame::new(Opcode::Request, payload).unwrap())
            .unwrap();
        client.send_cancel("req-42").unwrap();

        let reply = client.recv().unwrap();
        assert_eq!(reply.opcode, Opcode::Decision);
        let dec = DecisionFrame::unpack(&reply.payload, 5, 129_280).unwrap();
        assert!(dec.stop);
        assert_eq!(dec.keep, 2);
        assert_eq!(dec.outs, vec![10, 11]);
        server.join().unwrap();
    }

    #[test]
    fn unix_socket_loopback_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sock_path = std::env::temp_dir().join(format!("rapidtt-hw-{nanos}.sock"));
        let listener = UnixListener::bind(&sock_path).unwrap();
        let path_client = sock_path.clone();

        let server = thread::spawn(move || {
            let mut s = FrameStream::accept_unix(&listener).unwrap();
            let f = s.recv().unwrap();
            assert_eq!(f.opcode, Opcode::Event);
            s.send(&f).unwrap();
        });

        let mut client = FrameStream::connect_unix(&path_client).unwrap();
        let ev = format_event_line(&serde_json::json!({"ev": "ready", "rank": 0})).unwrap();
        client
            .send(&Frame::new(Opcode::Event, ev.into_bytes()).unwrap())
            .unwrap();
        let echoed = client.recv().unwrap();
        let parsed = parse_control_line(std::str::from_utf8(&echoed.payload).unwrap())
            .unwrap()
            .unwrap();
        assert!(matches!(parsed, ControlLine::Event(_)));
        server.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn control_line_and_decision_validation() {
        assert_eq!(
            parse_control_line("RAPIDTT_READY\n").unwrap(),
            Some(ControlLine::Ready)
        );
        assert_eq!(
            parse_control_line("stop abc-123\n").unwrap(),
            Some(ControlLine::Stop("abc-123".into()))
        );
        assert_eq!(
            parse_control_line("req 256\n").unwrap(),
            Some(ControlLine::RequestRecord(256))
        );
        assert!(validate_request_id("bad id with spaces").is_err());

        let bad_dec = DecisionFrame {
            stop: false,
            keep: 0,
            outs: vec![999],
            counter: 1,
        }
        .pack()
        .unwrap();
        assert!(DecisionFrame::unpack(&bad_dec, 1, 100).is_err());
        assert!(DecisionFrame::unpack(&bad_dec, 2, 1000).is_err());
    }
}
