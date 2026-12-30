import json
import os
import pathlib
from eth_account import Account
from solcx import compile_standard, get_installed_solc_versions, install_solc
from web3 import Web3


def compile_and_deploy(provider_uri: str = None):
    if "0.8.20" not in [str(v) for v in get_installed_solc_versions()]:
        install_solc("0.8.20")
    src = pathlib.Path("contracts/ShipmentEventRegistry.sol").read_text(encoding="utf-8")
    compiled = compile_standard(
        {
            "language": "Solidity",
            "sources": {"ShipmentEventRegistry.sol": {"content": src}},
            "settings": {
                "outputSelection": {"*": {"*": ["abi", "evm.bytecode"]}},
                "optimizer": {"enabled": True, "runs": 200},
            },
        },
        solc_version="0.8.20",
    )

    contract_data = compiled["contracts"]["ShipmentEventRegistry.sol"]["ShipmentEventRegistry"]
    abi = contract_data["abi"]
    bytecode = contract_data["evm"]["bytecode"]["object"]

    build_dir = pathlib.Path("contracts/build")
    build_dir.mkdir(parents=True, exist_ok=True)
    abi_path = build_dir / "shipment_registry_abi.json"
    abi_path.write_text(json.dumps(abi, indent=2), encoding="utf-8")
    print(f"Saved ABI to {abi_path}")

    uri = provider_uri or os.getenv("WEB3_PROVIDER_URI", "http://localhost:8545")
    w3 = Web3(Web3.HTTPProvider(uri))
    if not w3.is_connected():
        print(f"Ganache not reachable at {uri}. ABI compiled; deploy skipped.")
        return None

    admin_key = os.getenv("ADMIN_PRIVATE_KEY", "").strip()
    Contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    if admin_key:
        acct = Account.from_key(admin_key)
        deployer = acct.address
        tx = Contract.constructor().build_transaction(
            {
                "from": deployer,
                "nonce": w3.eth.get_transaction_count(deployer, "pending"),
                "gas": 1500000,
                "gasPrice": w3.eth.gas_price,
                "chainId": w3.eth.chain_id,
            }
        )
        signed = acct.sign_transaction(tx)
        raw_tx = getattr(signed, "raw_transaction", None) or signed.rawTransaction
        tx_hash = w3.eth.send_raw_transaction(raw_tx)
    else:
        deployer = w3.eth.accounts[0]
        tx_hash = Contract.constructor().transact({"from": deployer})

    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    info = {
        "contract_address": receipt.contractAddress,
        "deployer_address": deployer,
        "chain_id": w3.eth.chain_id,
        "deployment_tx_hash": receipt.transactionHash.hex(),
    }
    (build_dir / "shipment_registry_deployment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"SHIPMENT_REGISTRY_ADDRESS={receipt.contractAddress}")
    print(f"Deployer={deployer} ChainID={w3.eth.chain_id} TxHash={receipt.transactionHash.hex()}")
    return info


if __name__ == "__main__":
    compile_and_deploy()
