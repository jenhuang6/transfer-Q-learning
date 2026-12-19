"""Fixed, domain-separated roots for one independent simulation replicate.

Within-replicate sharing across methods/budgets is intentional pairing. Legacy
learner/corrector offsets stay unchanged beneath disjoint 128-bit role roots.
Dataset RNGs are unchanged; the actual expanded SeedSequence states are audited.
"""
import hashlib
import json

NAMESPACE = 'selective_transfer_v4_rng_repair_1'
ROLES = ('student', 'folds', 'main_corrector', 'gate', 'teacher_reliability')

def root_seed(replicate, role):
    if role not in ROLES and not role.startswith('teacher_'):
        raise ValueError('unknown RNG component role')
    payload = json.dumps([NAMESPACE, int(replicate), role], separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], byteorder='big')

def correction_seed(replicate, source_position):
    return root_seed(replicate, 'main_corrector') + 13 * int(source_position)
