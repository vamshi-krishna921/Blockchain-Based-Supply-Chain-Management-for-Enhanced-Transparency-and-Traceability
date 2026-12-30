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
