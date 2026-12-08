"""Strict evidence identity. Old scope/hash substitution was retired with P5 data."""
import hashlib

def digest(data):
    return hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()

def projected(protocol):
    return protocol

def canonical_runtime(path, data):
    return digest(data)

def included_job(name, protocol):
    return True
