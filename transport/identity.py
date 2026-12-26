"""Local TLS server identity and immutable pins."""
from datetime import datetime, timedelta, timezone
import ipaddress
import os
import secrets
import ssl


def _write(path, data):
    """Never overwrite an identity. A partial write must not become a trusted peer."""
    tmp = path.with_name(secrets.token_hex(16) + ".tmp")
    try:
        with os.fdopen(os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
            f.write(data)
        if os.name == "nt":
            tmp.rename(path)  # Windows rename refuses an existing destination.
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _identity(folder, hostname):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as ser
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID as Usage

    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    keyfile, certfile = folder / "identity.key", folder / "identity.pem"
    if not keyfile.exists() and not certfile.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, secrets.token_hex(16))])
        now = datetime.now(timezone.utc)
        ident = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
        cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=365))
                .add_extension(ident, False)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ident), False)
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
                .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, None, None), True)
                .add_extension(x509.ExtendedKeyUsage([Usage.SERVER_AUTH]), False))
        if hostname:
            try:
                san = x509.IPAddress(ipaddress.ip_address(hostname))
            except ValueError:
                san = x509.DNSName(hostname)
            cert = cert.add_extension(x509.SubjectAlternativeName([san]), False)
        signed = cert.sign(key, hashes.SHA256())
        _write(keyfile, key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
        _write(certfile, signed.public_bytes(ser.Encoding.PEM))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certfile, keyfile)
    return tls, ssl.PEM_cert_to_DER_cert(certfile.read_text("ascii"))


def _public(der):
    from cryptography import x509
    from cryptography.x509.oid import ExtendedKeyUsageOID as Usage

    cert = x509.load_der_x509_certificate(der)
    cert.verify_directly_issued_by(cert)
    role = Usage.SERVER_AUTH
    now = datetime.now(timezone.utc)
    if (cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
            or role not in cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
            or not cert.not_valid_before_utc <= now < cert.not_valid_after_utc):
        raise ValueError("invalid TLS server identity")
    return ssl.DER_cert_to_PEM_cert(der).encode("ascii")


def _store(path, pem):
    try:
        _write(path, pem)
    except FileExistsError:
        if path.read_bytes() != pem:
            raise PermissionError("different identity already stored")
