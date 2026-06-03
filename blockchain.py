import time
import json
import hashlib
import random
from dataclasses import dataclass, asdict

@dataclass
class IoTNode:
    node_id: str
    detection_accuracy: float
    trust_score: float
    energy_efficiency: float
    latency_score: float
    data_quality: float
    malicious: bool = False

    def benefit_score(self):
        return (
            0.30 * self.detection_accuracy +
            0.20 * self.trust_score +
            0.20 * self.energy_efficiency +
            0.15 * self.latency_score +
            0.15 * self.data_quality
        )

@dataclass
class Transaction:
    device_id: str
    asset_class: str
    confidence: float
    image_hash: str
    gps_hash: str
    timestamp: float
    trust_score: float
    model_version: str

class Block:
    def __init__(self, index, transactions, previous_hash, validator_id):
        self.index = index
        self.transactions = transactions
        self.previous_hash = previous_hash
        self.validator_id = validator_id
        self.timestamp = time.time()
        self.nonce = random.randint(1, 10_000)
        self.hash = self.compute_hash()

    def compute_hash(self):
        block_string = json.dumps({
            "index": self.index,
            "transactions": [asdict(t) for t in self.transactions],
            "previous_hash": self.previous_hash,
            "validator_id": self.validator_id,
            "timestamp": self.timestamp,
            "nonce": self.nonce
        }, sort_keys=True)
        return hashlib.sha256(block_string.encode()).hexdigest()

class ProofOfBenefitBlockchain:
    def __init__(self):
        self.chain = []
        self.create_genesis_block()

    def create_genesis_block(self):
        genesis = Block(0, [], "0", "GENESIS")
        self.chain.append(genesis)

    def select_validator(self, nodes):
        eligible = [n for n in nodes if n.trust_score >= 0.50]
        if not eligible:
            eligible = nodes
        return max(eligible, key=lambda n: n.benefit_score())

    def add_block(self, transactions, validator):
        previous_hash = self.chain[-1].hash
        block = Block(len(self.chain), transactions, previous_hash, validator.node_id)
        self.chain.append(block)
        return block

    def validate_chain(self):
        for i in range(1, len(self.chain)):
            current = self.chain[i]
            previous = self.chain[i - 1]

            if current.previous_hash != previous.hash:
                return False
            if current.hash != current.compute_hash():
                return False

        return True

def sha256_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()

def simulate_nodes(num_nodes=20, malicious_ratio=0.20):
    nodes = []
    malicious_count = int(num_nodes * malicious_ratio)

    for i in range(num_nodes):
        malicious = i < malicious_count

        if malicious:
            trust = random.uniform(0.10, 0.45)
            accuracy = random.uniform(0.30, 0.65)
            data_quality = random.uniform(0.20, 0.55)
        else:
            trust = random.uniform(0.65, 0.98)
            accuracy = random.uniform(0.75, 0.98)
            data_quality = random.uniform(0.70, 0.98)

        nodes.append(IoTNode(
            node_id=f"EDGE_{i:03d}",
            detection_accuracy=accuracy,
            trust_score=trust,
            energy_efficiency=random.uniform(0.55, 0.95),
            latency_score=random.uniform(0.55, 0.95),
            data_quality=data_quality,
            malicious=malicious
        ))

    return nodes

def simulate_transactions(nodes, count=50):
    classes = [
        "aircraft", "drone", "helicopter", "missile", "radar",
        "ship", "submarine", "tank", "truck", "vehicle",
        "weapon", "soldier"
    ]

    txs = []
    for _ in range(count):
        node = random.choice(nodes)
        asset_class = random.choice(classes)
        confidence = random.uniform(0.40, 0.99)

        txs.append(Transaction(
            device_id=node.node_id,
            asset_class=asset_class,
            confidence=confidence,
            image_hash=sha256_hash(f"{node.node_id}-{asset_class}-{time.time()}"),
            gps_hash=sha256_hash(f"gps-{random.random()}"),
            timestamp=time.time(),
            trust_score=node.trust_score,
            model_version="THDDCNN-PCO-v1"
        ))

    return txs

def run_blockchain_simulation(num_nodes=20, tx_per_round=50, rounds=10, malicious_ratio=0.20):
    nodes = simulate_nodes(num_nodes, malicious_ratio)
    blockchain = ProofOfBenefitBlockchain()

    records = []
    rejected_malicious = 0
    malicious_attempts = 0

    for r in range(rounds):
        txs = simulate_transactions(nodes, tx_per_round)
        start = time.time()
        validator = blockchain.select_validator(nodes)

        if validator.malicious:
            malicious_attempts += 1

        block = blockchain.add_block(txs, validator)
        consensus_delay = time.time() - start

        if not validator.malicious:
            rejected_malicious += sum(1 for n in nodes if n.malicious and n.trust_score < validator.trust_score)

        records.append({
            "round": r + 1,
            "validator_id": validator.node_id,
            "validator_benefit_score": validator.benefit_score(),
            "validator_trust_score": validator.trust_score,
            "block_hash": block.hash,
            "block_generation_time_sec": consensus_delay,
            "transaction_count": len(txs),
            "throughput_tps": len(txs) / max(consensus_delay, 1e-6),
            "chain_valid": blockchain.validate_chain(),
            "selected_validator_malicious": validator.malicious
        })

    malicious_rejection_rate = rejected_malicious / max(1, malicious_attempts + rejected_malicious)

    summary = {
        "chain_length": len(blockchain.chain),
        "chain_valid": blockchain.validate_chain(),
        "avg_block_generation_time_sec": sum(r["block_generation_time_sec"] for r in records) / len(records),
        "avg_throughput_tps": sum(r["throughput_tps"] for r in records) / len(records),
        "malicious_validator_selection_count": sum(1 for r in records if r["selected_validator_malicious"]),
        "malicious_rejection_rate": malicious_rejection_rate
    }

    return records, summary
