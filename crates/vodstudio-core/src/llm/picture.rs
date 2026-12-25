//! Pictures in requests: how one travels (base64, named by its kind where an API asks), and the test pictures a
//! model is shown to prove it reads them ([`super::test_sight`]).

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// Side of a test picture, pixels.
const SIDE: u32 = 64;

/// Standard base64 with padding: how a picture travels in a request.
pub(super) fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, &b)| n | (u32::from(b) << (16 - 8 * i)));
        for i in 0..4 {
            out.push(if i <= chunk.len() { ALPHABET[(n >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

/// A picture's media type, by its first bytes: a PNG (a test picture), else a JPEG (a frame).
pub(super) fn media_type(picture: &[u8]) -> &'static str {
    if picture.starts_with(&PNG_SIGNATURE) { "image/png" } else { "image/jpeg" }
}

/// A picture as a data URL: how OpenAI-compatible servers take one.
pub(super) fn data_url(picture: &[u8]) -> String {
    format!("data:{};base64,{}", media_type(picture), base64(picture))
}

/// A square of one colour as a PNG: a picture any model that reads pictures can name, small enough to build here.
/// Its pixels are stored as they are (deflate's stored block), so it takes no compressor.
pub(super) fn flat(rgb: [u8; 3]) -> Vec<u8> {
    // A row: its filter (none), then its pixels.
    let row: Vec<u8> = std::iter::once(0).chain(std::iter::repeat_n(rgb, SIDE as usize).flatten()).collect();
    let rows = row.repeat(SIDE as usize);
    // zlib: its header, one last stored block (its length, then the length's complement), the rows' checksum.
    let len = u16::try_from(rows.len()).expect("a test picture's rows fit one stored block");
    let mut packed = vec![0x78, 0x01, 0x01];
    packed.extend_from_slice(&len.to_le_bytes());
    packed.extend_from_slice(&(!len).to_le_bytes());
    packed.extend_from_slice(&rows);
    packed.extend_from_slice(&adler32(&rows).to_be_bytes());
    // Width and height, then: 8 bits a channel, RGB, deflate, the standard filters, not interlaced.
    let mut header = [SIDE.to_be_bytes(), SIDE.to_be_bytes()].concat();
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = PNG_SIGNATURE.to_vec();
    for (kind, data) in [(b"IHDR", header.as_slice()), (b"IDAT", packed.as_slice()), (b"IEND", &[][..])] {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let checked = png.len();
        png.extend_from_slice(kind);
        png.extend_from_slice(data);
        png.extend_from_slice(&crc32(&png[checked..]).to_be_bytes());
    }
    png
}

/// zlib's checksum of the bytes it packs.
fn adler32(bytes: &[u8]) -> u32 {
    let (a, b) = bytes.iter().fold((1u32, 0u32), |(a, b), &byte| {
        let a = (a + u32::from(byte)) % 65_521;
        (a, (b + a) % 65_521)
    });
    (b << 16) | a
}

/// A PNG chunk's checksum (bit by bit: a test picture is a few kilobytes).
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_travel_as_base64() {
        assert_eq!(
            (base64(b""), base64(b"f"), base64(b"fo"), base64(b"foo")),
            ("".into(), "Zg==".into(), "Zm8=".into(), "Zm9v".into())
        );
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64(&[0xff, 0xd8, 0xff, 0xe0]), "/9j/4A==");
    }

    #[test]
    fn a_picture_is_named_by_its_first_bytes() {
        assert_eq!(media_type(&flat([255, 221, 0])), "image/png");
        assert_eq!(media_type(&[0xFF, 0xD8, 0xFF, 0xE0]), "image/jpeg");
        assert!(data_url(&[0xFF, 0xD8, 0xFF]).starts_with("data:image/jpeg;base64,/9j/"));
    }

    #[test]
    fn a_test_picture_is_a_whole_png() {
        // The checksums' published test values.
        assert_eq!((crc32(b"123456789"), adler32(b"Wikipedia")), (0xCBF4_3926, 0x11E6_0398));
        let png = flat([0, 153, 68]);
        assert!(png.starts_with(&PNG_SIGNATURE));
        // IHDR: 13 bytes, 64 x 64.
        assert_eq!(png[8..24], [0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 0, 64, 0, 0, 0, 64]);
        // IDAT: zlib's header and one stored block of 64 rows, a filter byte and 64 pixels each.
        let rows = 64 * (1 + 3 * 64);
        assert_eq!(png[33..37], ((2 + 5 + rows + 4) as u32).to_be_bytes());
        assert_eq!(png[41..46], [0x78, 0x01, 0x01, 0x40, 0x30], "12,352 bytes stored");
        assert_eq!(png[48..52], [0, 0, 153, 68], "a row starts with its filter, then a pixel");
        // IEND, as every PNG ends.
        assert_eq!(png[png.len() - 12..], [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]);
    }
}
