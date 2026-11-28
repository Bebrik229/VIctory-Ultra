//! Minimal exact BLAKE3 (256-bit) for container-hash matching in `emit`,
//! keeping `victory-shader` dependency-free (`Cargo.lock` untouched).

const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

#[inline]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
}

fn compress(cv: &[u32; 8], block: &[u8; 64], block_len: u32, counter: u64, flags: u32) -> [u32; 16] {
    let mut m = [0u32; 16];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        m[i] = u32::from_le_bytes(chunk.try_into().unwrap());
    }
    let mut s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    round(&mut s, &m);
    for _ in 0..6 {
        let mut next = [0u32; 16];
        for i in 0..16 {
            next[i] = m[MSG_PERMUTATION[i]];
        }
        m = next;
        round(&mut s, &m);
    }
    for i in 0..8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    s
}

struct Output {
    input_cv: [u32; 8],
    block: [u8; 64],
    block_len: u32,
    counter: u64,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        let out = compress(&self.input_cv, &self.block, self.block_len, self.counter, self.flags);
        out[..8].try_into().unwrap()
    }

    fn root_hash(&self) -> [u8; 32] {
        let words = compress(
            &self.input_cv,
            &self.block,
            self.block_len,
            self.counter,
            self.flags | ROOT,
        );
        let mut bytes = [0u8; 32];
        for (i, &w) in words[..8].iter().enumerate() {
            bytes[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

fn chunk_output(chunk: &[u8], counter: u64) -> Output {
    if chunk.is_empty() {
        return Output {
            input_cv: IV,
            block: [0u8; 64],
            block_len: 0,
            counter,
            flags: CHUNK_START | CHUNK_END,
        };
    }
    let mut cv = IV;
    let blocks: Vec<&[u8]> = chunk.chunks(64).collect();
    for (i, &b) in blocks[..blocks.len() - 1].iter().enumerate() {
        let block: [u8; 64] = b.try_into().unwrap();
        let flags = if i == 0 { CHUNK_START } else { 0 };
        let out = compress(&cv, &block, 64, counter, flags);
        cv = out[..8].try_into().unwrap();
    }
    let last = blocks[blocks.len() - 1];
    let mut block = [0u8; 64];
    block[..last.len()].copy_from_slice(last);
    let start = if blocks.len() == 1 { CHUNK_START } else { 0 };
    Output {
        input_cv: cv,
        block,
        block_len: last.len() as u32,
        counter,
        flags: start | CHUNK_END,
    }
}

fn parent_output(left: [u32; 8], right: [u32; 8]) -> Output {
    let mut block = [0u8; 64];
    for (i, &w) in left.iter().enumerate() {
        block[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, &w) in right.iter().enumerate() {
        block[32 + 4 * i..32 + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    Output {
        input_cv: IV,
        block,
        block_len: 64,
        counter: 0,
        flags: PARENT,
    }
}

pub(super) fn hex16(input: &[u8]) -> String {
    let bytes = blake3_256(input);
    let mut out = String::with_capacity(16);
    for &b in &bytes[..8] {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub(super) fn blake3_256(input: &[u8]) -> [u8; 32] {
    if input.is_empty() {
        return chunk_output(&[], 0).root_hash();
    }
    let chunks: Vec<&[u8]> = input.chunks(1024).collect();
    let mut stack: Vec<[u32; 8]> = Vec::new();
    for (counter, &chunk) in chunks[..chunks.len() - 1].iter().enumerate() {
        let mut new_cv = chunk_output(chunk, counter as u64).chaining_value();
        let mut total = (counter + 1) as u64;
        while total & 1 == 0 {
            let left = stack.pop().expect("balanced tree");
            new_cv = parent_output(left, new_cv).chaining_value();
            total >>= 1;
        }
        stack.push(new_cv);
    }
    let last_idx = chunks.len() - 1;
    let mut out = chunk_output(chunks[last_idx], last_idx as u64);
    while let Some(left) = stack.pop() {
        out = parent_output(left, out.chaining_value());
    }
    out.root_hash()
}

#[cfg(test)]
mod tests {
    use super::hex16;

    /// Official BLAKE3 test vectors (`test_vectors.json`, input `i % 251`).
    fn official_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn matches_official_blake3_vectors_across_chunk_boundaries() {
        assert_eq!(hex16(&official_input(0)), "af1349b9f5f9a1a6");
        assert_eq!(hex16(&official_input(1)), "2d3adedff11b61f1");
        assert_eq!(hex16(&official_input(64)), "4eed7141ea4a5cd4");
        assert_eq!(hex16(&official_input(65)), "de1e5fa0be70df6d");
        assert_eq!(hex16(&official_input(1024)), "42214739f095a406");
        assert_eq!(hex16(&official_input(1025)), "d00278ae47eb27b3");
        assert_eq!(hex16(&official_input(2048)), "e776b6028c7cd22a");
        assert_eq!(hex16(&official_input(3073)), "7124b49501012f81");
    }
}
