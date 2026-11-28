import hashlib

from tcams.integrity import matches_recorded_hash, normalized_sha256


def test_normalized_hash_ignores_line_endings_but_not_content(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    a.write_bytes(b"x\ny\n")
    b.write_bytes(b"x\r\ny\r\n")
    c.write_bytes(b"x\ny2\n")
    assert normalized_sha256(a) == normalized_sha256(b) != normalized_sha256(c)


def _h(b):
    return hashlib.sha256(b).hexdigest()


def test_same_table_matches_under_either_line_ending(tmp_path):
    lf, crlf = b"a,b\n1,2\n3,4\n", b"a,b\r\n1,2\r\n3,4\r\n"
    for written in (lf, crlf):
        path = tmp_path / "t.csv"
        path.write_bytes(written)
        # A hash recorded on either platform verifies the file written on the other.
        assert matches_recorded_hash(path, _h(lf))
        assert matches_recorded_hash(path, _h(crlf))


def test_changed_content_is_still_rejected(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(b"a,b\n1,2\n")
    assert not matches_recorded_hash(path, _h(b"a,b\n1,3\n"))
    assert not matches_recorded_hash(path, "0" * 64)
