/// A download with a pinned size and SHA-256. See the trained tagger pack in
/// [`disfluency::PACK_DOWNLOAD`](crate::disfluency::PACK_DOWNLOAD).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RemoteFile {
    pub url: &'static str,
    /// The file name to keep for the downloaded copy.
    pub name: &'static str,
    /// Its size in bytes.
    pub bytes: u64,
    /// Its SHA-256 in lower-case hex.
    pub sha256: &'static str,
}

impl RemoteFile {
    /// Describes the file `name` at `url`. The expected size is `bytes` and `sha256` is the
    /// SHA-256 digest in lowercase hexadecimal.
    pub const fn new(
        url: &'static str,
        name: &'static str,
        bytes: u64,
        sha256: &'static str,
    ) -> RemoteFile {
        RemoteFile {
            url,
            name,
            bytes,
            sha256,
        }
    }
}
