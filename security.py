import random
import hashlib

def verify_hash_integrity(original_payload, received_payload):
    h1 = hashlib.sha256(original_payload.encode()).hexdigest()
    h2 = hashlib.sha256(received_payload.encode()).hexdigest()
    return h1 == h2

def simulate_security_metrics(num_trials=200, malicious_ratio=0.20):
    tamper_detected = 0
    tamper_total = 0
    replay_detected = 0
    replay_total = 0
    false_block_accept = 0
    malicious_blocks = 0
    integrity_success = 0

    seen_nonces = set()

    for i in range(num_trials):
        payload = f"asset_event_{i}_{random.random()}"
        malicious = random.random() < malicious_ratio

        if malicious:
            tamper_total += 1
            malicious_blocks += 1
            received = payload + "_tampered"

            if not verify_hash_integrity(payload, received):
                tamper_detected += 1
            else:
                false_block_accept += 1
        else:
            received = payload
            if verify_hash_integrity(payload, received):
                integrity_success += 1

        nonce = random.randint(1, int(num_trials * 0.75))
        if nonce in seen_nonces:
            replay_total += 1
            replay_detected += 1
        else:
            seen_nonces.add(nonce)

    return {
        "data_integrity_verification_rate": integrity_success / max(1, num_trials - tamper_total),
        "tamper_detection_accuracy": tamper_detected / max(1, tamper_total),
        "replay_attack_detection_rate": replay_detected / max(1, replay_total),
        "false_block_acceptance_rate": false_block_accept / max(1, malicious_blocks),
        "malicious_ratio": malicious_ratio
    }
