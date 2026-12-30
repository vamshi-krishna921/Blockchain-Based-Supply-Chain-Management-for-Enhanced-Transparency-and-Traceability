import json
import os
import pathlib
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

    acct = w3.eth.accounts[0]
    Contract = w3.eth.contract(abi=abi, bytecode=bytecode)
    tx_hash = Contract.constructor().transact({"from": acct})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    print(f"SHIPMENT_REGISTRY_ADDRESS={receipt.contractAddress}")
    return receipt.contractAddress


if __name__ == "__main__":
    compile_and_deploy()
