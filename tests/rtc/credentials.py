"""Ephemeral local CA and distinct synthetic peers. No system trust-store changes."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import ssl
import tempfile


def contexts(case):
    Path("build").mkdir(exist_ok=True)
    folder = Path(case.enterContext(tempfile.TemporaryDirectory(dir="build")))
    return generate(folder)


def generate(folder):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization as ser
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID as Role, NameOID

    now = datetime.now(timezone.utc)

    def issue(label, role=None):
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, label)])
        builder = (x509.CertificateBuilder().subject_name(name)
                   .issuer_name(ca.subject if role else name)
                   .public_key(key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - timedelta(minutes=1))
                   .not_valid_after(now + timedelta(hours=1))
                   .add_extension(x509.BasicConstraints(ca=not role, path_length=None), True)
                   .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
                   .add_extension(x509.KeyUsage(True, False, False, False, False, not role,
                                               not role, False, False), True))
        if role:
            builder = (builder.add_extension(x509.ExtendedKeyUsage([role]), False)
                       .add_extension(x509.SubjectAlternativeName([x509.DNSName(label)]), False)
                       .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(
                           ca_key.public_key()), False))
        return key, builder.sign(ca_key if role else key, hashes.SHA256())

    ca_key, ca = issue("local test CA")

    def context(label, role, protocol):
        key, cert = issue(label, role)
        ctx = ssl.SSLContext(protocol)
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.load_verify_locations(cadata=ca.public_bytes(ser.Encoding.PEM).decode())
        path = folder / label
        path.write_bytes(cert.public_bytes(ser.Encoding.PEM) +
                         key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8,
                                           ser.NoEncryption()))
        from transport.signaling import SINGLE_PROTOCOLS
        ctx.set_alpn_protocols(list(SINGLE_PROTOCOLS))
        ctx.load_cert_chain(path)
        return ctx, cert.public_bytes(ser.Encoding.DER)

    (folder / "ca.pem").write_bytes(ca.public_bytes(ser.Encoding.PEM))
    client, identity = context("client", Role.CLIENT_AUTH, ssl.PROTOCOL_TLS_CLIENT)
    server, _ = context("localhost", Role.SERVER_AUTH, ssl.PROTOCOL_TLS_SERVER)
    return client, server, identity, folder
