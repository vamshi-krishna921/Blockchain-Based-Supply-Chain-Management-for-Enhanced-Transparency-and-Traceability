import json
import logging
import os

logger = logging.getLogger(__name__)

try:
    from web3 import Web3
    try:
        from web3.middleware import ExtraDataToPOAMiddleware as _poa_middleware
    except ImportError:
        from web3.middleware import geth_poa_middleware as _poa_middleware
    from eth_account import Account
    HAS_WEB3 = True
except ImportError:
    HAS_WEB3 = False


class ChainService:
    def __init__(self, config):
        if not HAS_WEB3:
            raise RuntimeError("web3 package is not installed")
        uri = config.get("WEB3_PROVIDER_URI")
        addr = config.get("CONTRACT_ADDRESS")
        abi_path = config.get("CONTRACT_ABI_PATH")
        if not addr or not abi_path or not os.path.exists(abi_path):
            raise RuntimeError("Smart contract not deployed or ABI missing")

        self.w3 = Web3(Web3.HTTPProvider(uri))
        self.w3.middleware_onion.inject(_poa_middleware, layer=0)
        with open(abi_path, "r", encoding="utf-8") as f:
            self.abi = json.load(f)
        self.address = Web3.to_checksum_address(addr)
        self.contract = self.w3.eth.contract(address=self.address, abi=self.abi)
        self.admin_key = config.get("ADMIN_PRIVATE_KEY", "")
        self.chain_id = self.w3.eth.chain_id

    def _send(self, fn, gas=400000):
        acct = Account.from_key(self.admin_key)
        nonce = self.w3.eth.get_transaction_count(acct.address, "pending")
        tx = fn.build_transaction({
            "from": acct.address,
            "nonce": nonce,
            "gas": gas,
            "gasPrice": self.w3.eth.gas_price,
            "chainId": self.chain_id,
        })
        signed = acct.sign_transaction(tx)
        raw_tx = getattr(signed, "raw_transaction", None) or signed.rawTransaction
        txh = self.w3.eth.send_raw_transaction(raw_tx)
        rcpt = self.w3.eth.wait_for_transaction_receipt(txh, timeout=120)
        if rcpt.status != 1:
            raise RuntimeError(f"revert {txh.hex()}")
        return rcpt

    def register_product(self, serial, metadata_hash):
        return self._send(self.contract.functions.registerProduct(serial, metadata_hash))

    def transfer_product(self, serial, new_owner, status):
        return self._send(self.contract.functions.transferProduct(serial, new_owner, status))

    def anchor_artifact(self, hex_hash, kind):
        b32 = bytes.fromhex(hex_hash.replace("0x", "").ljust(64, "0")[:64])
        return self._send(self.contract.functions.anchorArtifact(b32, kind))

    def get_product(self, serial):
        return self.contract.functions.getProduct(serial).call()

    def get_ownership_history(self, serial):
        return self.contract.functions.getOwnershipHistory(serial).call()


class ShipmentRegistryClient:
    """Web3.py client for ShipmentEventRegistry.sol on local Ganache."""

    def __init__(self, config):
        if not HAS_WEB3:
            raise RuntimeError("web3 package is not installed")
        uri = config.get("WEB3_PROVIDER_URI")
        addr = config.get("SHIPMENT_REGISTRY_ADDRESS")
        abi_path = config.get("SHIPMENT_REGISTRY_ABI_PATH")
        if not addr or not abi_path or not os.path.exists(abi_path):
            raise RuntimeError("ShipmentEventRegistry not deployed or ABI missing")

        self.w3 = Web3(Web3.HTTPProvider(uri))
        self.w3.middleware_onion.inject(_poa_middleware, layer=0)
        with open(abi_path, "r", encoding="utf-8") as f:
            self.abi = json.load(f)
        self.address = Web3.to_checksum_address(addr)
        self.contract = self.w3.eth.contract(address=self.address, abi=self.abi)
        self.admin_key = config.get("ADMIN_PRIVATE_KEY", "")
        self.chain_id = self.w3.eth.chain_id

    def _to_bytes32(self, hex_hash: str) -> bytes:
        clean = (hex_hash or "").replace("0x", "")
        if len(clean) != 64:
            raise ValueError("Expected 64-character SHA-256 hex digest")
        return bytes.fromhex(clean)

    def send_event_tx(self, shipment_id: int, sequence_number: int, event_hash: str, gas: int = 300000) -> str:
        """Submit recordEvent transaction and immediately return its 0x tx hash."""
        b32 = self._to_bytes32(event_hash)
        fn = self.contract.functions.recordEvent(int(shipment_id), int(sequence_number), b32)
        if self.admin_key:
            acct = Account.from_key(self.admin_key)
            nonce = self.w3.eth.get_transaction_count(acct.address, "pending")
            tx = fn.build_transaction({
                "from": acct.address,
                "nonce": nonce,
                "gas": gas,
                "gasPrice": self.w3.eth.gas_price,
                "chainId": self.chain_id,
            })
            signed = acct.sign_transaction(tx)
            raw_tx = getattr(signed, "raw_transaction", None) or signed.rawTransaction
            txh = self.w3.eth.send_raw_transaction(raw_tx)
        else:
            txh = fn.transact({"from": self.w3.eth.accounts[0], "gas": gas})
        tx_hex = txh.hex() if hasattr(txh, "hex") else str(txh)
        return tx_hex if tx_hex.startswith("0x") else ("0x" + tx_hex)

    def wait_for_receipt(self, tx_hex: str, timeout: int = 120):
        rcpt = self.w3.eth.wait_for_transaction_receipt(tx_hex, timeout=timeout)
        if rcpt.status != 1:
            raise RuntimeError(f"Transaction reverted: {tx_hex}")
        return rcpt

    def get_receipt_if_mined(self, tx_hex: str):
        """Return transaction receipt if mined, else None if still pending."""
        try:
            return self.w3.eth.get_transaction_receipt(tx_hex)
        except Exception:
            return None

    def submit_event(self, shipment_id: int, sequence_number: int, event_hash: str, gas: int = 300000):
        tx_hex = self.send_event_tx(shipment_id, sequence_number, event_hash, gas=gas)
        return self.wait_for_receipt(tx_hex)

    def verify_event(self, shipment_id: int, sequence_number: int, expected_hash: str) -> bool:
        b32 = self._to_bytes32(expected_hash)
        return bool(self.contract.functions.verifyEvent(int(shipment_id), int(sequence_number), b32).call())


def build_shipment_event(
    shipment_id: int,
    actor_id: int,
    event_type: str,
    description: str,
    route_segment_id: int = None,
    timestamp=None,
) -> "ShipmentEvent":
    """Create an uncommitted, hash-linked ShipmentEvent inside the caller's transaction."""
    from datetime import datetime, timezone
    from ..extensions import db
    from ..models.shipment import GENESIS_EVENT_HASH, ShipmentEvent, _normalize_utc, compute_shipment_event_hash

    ts = _normalize_utc(timestamp or datetime.now(timezone.utc))
    last_ev = (
        ShipmentEvent.query.filter_by(shipment_id=shipment_id)
        .order_by(ShipmentEvent.sequence_number.desc())
        .first()
    )
    seq = (last_ev.sequence_number + 1) if last_ev else 1
    prev_hash = last_ev.event_hash if last_ev else GENESIS_EVENT_HASH
    ev_hash = compute_shipment_event_hash(
        shipment_id=shipment_id,
        sequence_number=seq,
        actor_id=actor_id,
        event_type=event_type,
        description=description,
        timestamp=ts,
        route_segment_id=route_segment_id,
        previous_event_hash=prev_hash,
    )

    ev = ShipmentEvent(
        shipment_id=shipment_id,
        route_segment_id=route_segment_id,
        actor_id=actor_id,
        sequence_number=seq,
        event_type=event_type,
        description=description,
        timestamp=ts,
        previous_event_hash=prev_hash,
        event_hash=ev_hash,
        blockchain_status="PENDING",
    )
    db.session.add(ev)
    return ev


def record_shipment_event(
    shipment_id: int,
    actor_id: int,
    event_type: str,
    description: str,
    route_segment_id: int = None,
    timestamp=None,
    registry=None,
):
    """Persist an append-only ShipmentEvent (PENDING) and anchor its SHA-256 hash on-chain."""
    from ..extensions import db

    ev = build_shipment_event(
        shipment_id=shipment_id,
        actor_id=actor_id,
        event_type=event_type,
        description=description,
        route_segment_id=route_segment_id,
        timestamp=timestamp,
    )
    db.session.commit()
    return _anchor_existing_event(ev, registry=registry)


def _is_timeout_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    return isinstance(exc, TimeoutError) or "timeexhausted" in name or "timeout" in name


def _anchor_existing_event(ev, registry=None):
    from ..extensions import db

    if registry is None:
        ev.blockchain_status = "FAILED"
        db.session.commit()
        return ev

    # Do not duplicate if already verified on-chain
    try:
        if registry.verify_event(ev.shipment_id, ev.sequence_number, ev.event_hash):
            ev.blockchain_status = "CONFIRMED"
            db.session.commit()
            return ev
    except Exception:
        pass

    # If a tx_hash was already submitted and is PENDING, check receipt first
    if ev.blockchain_tx_hash and ev.blockchain_status == "PENDING":
        rcpt = registry.get_receipt_if_mined(ev.blockchain_tx_hash)
        if rcpt is None:
            return ev
        if rcpt.status == 1:
            ev.block_number = int(rcpt.blockNumber)
            ev.blockchain_status = "CONFIRMED"
            db.session.commit()
            return ev
        ev.blockchain_status = "FAILED"
        db.session.commit()
        return ev

    try:
        tx_hex = registry.send_event_tx(ev.shipment_id, ev.sequence_number, ev.event_hash)
        ev.blockchain_tx_hash = tx_hex
        db.session.commit()
    except Exception as exc:
        logger.warning(f"Blockchain submission failed for event {ev.id}: {exc}")
        ev.blockchain_status = "FAILED"
        db.session.commit()
        return ev

    try:
        rcpt = registry.wait_for_receipt(tx_hex)
        ev.block_number = int(rcpt.blockNumber)
        ev.blockchain_status = "CONFIRMED"
    except Exception as exc:
        if _is_timeout_error(exc):
            logger.warning(f"Blockchain receipt timeout for event {ev.id}; keeping PENDING with tx_hash")
            ev.blockchain_status = "PENDING"
        else:
            logger.warning(f"Blockchain execution failed for event {ev.id}: {exc}")
            ev.blockchain_status = "FAILED"
    db.session.commit()
    return ev


def retry_shipment_event(event_id: int, registry=None):
    """Retry anchoring a PENDING or FAILED ShipmentEvent without creating a duplicate DB row."""
    from ..extensions import db
    from ..models.shipment import ShipmentEvent

    ev = db.session.get(ShipmentEvent, event_id)
    if not ev:
        raise ValueError(f"ShipmentEvent {event_id} not found")
    if ev.blockchain_status == "CONFIRMED":
        return ev
    return _anchor_existing_event(ev, registry=registry)


def verify_shipment_event(event_id: int, registry=None) -> dict:
    """Verify DB hash integrity, sequence/previous-hash continuity, and on-chain anchor."""
    from ..extensions import db
    from ..models.shipment import GENESIS_EVENT_HASH, ShipmentEvent, compute_shipment_event_hash

    ev = db.session.get(ShipmentEvent, event_id)
    if not ev:
        return {"valid": False, "status": "MISSING", "checks": {}, "details": "Event not found."}

    recomputed = compute_shipment_event_hash(
        shipment_id=ev.shipment_id,
        sequence_number=ev.sequence_number,
        actor_id=ev.actor_id,
        event_type=ev.event_type,
        description=ev.description,
        timestamp=ev.timestamp,
        route_segment_id=ev.route_segment_id,
        previous_event_hash=ev.previous_event_hash,
    )
    hash_matches = recomputed == ev.event_hash

    if ev.sequence_number == 1:
        seq_ok = True
        prev_ok = ev.previous_event_hash == GENESIS_EVENT_HASH
    else:
        prev_ev = ShipmentEvent.query.filter_by(
            shipment_id=ev.shipment_id, sequence_number=ev.sequence_number - 1
        ).first()
        seq_ok = prev_ev is not None
        prev_ok = bool(prev_ev and ev.previous_event_hash == prev_ev.event_hash)

    onchain_ok = None
    if registry is not None:
        try:
            onchain_ok = bool(registry.verify_event(ev.shipment_id, ev.sequence_number, ev.event_hash))
        except Exception as exc:
            logger.warning(f"On-chain verification failed for event {ev.id}: {exc}")
            onchain_ok = False

    checks = {
        "db_hash_matches": hash_matches,
        "sequence_continuous": seq_ok,
        "previous_hash_continuous": prev_ok,
        "onchain_verified": onchain_ok,
    }

    if not hash_matches:
        return {"valid": False, "status": "TAMPERED", "checks": checks, "details": "Database event hash mismatch."}
    if not seq_ok or not prev_ok:
        return {"valid": False, "status": "CHAIN_BROKEN", "checks": checks, "details": "Sequence or previous_event_hash discontinuity."}
    if registry is None:
        return {"valid": False, "status": "OFFCHAIN_ONLY", "checks": checks, "details": "Blockchain node unavailable for on-chain check."}
    if not onchain_ok:
        return {"valid": False, "status": "NOT_ON_CHAIN", "checks": checks, "details": "Event hash missing or mismatched on-chain."}
    return {"valid": True, "status": "VALID", "checks": checks, "details": "Database and on-chain hashes verified."}
