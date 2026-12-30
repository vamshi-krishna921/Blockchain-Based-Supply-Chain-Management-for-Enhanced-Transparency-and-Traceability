from solcx import compile_standard, install_solc
from web3 import Web3
import json
import os
import pathlib

install_solc("0.8.20")
src = pathlib.Path("contracts/SupplyChain.sol").read_text()
compiled = compile_standard({
    "language": "Solidity",
    "sources": {"SupplyChain.sol": {"content": src}},
    "settings": {
        "outputSelection": {"*": {"*": ["abi", "evm.bytecode"]}},
        "optimizer": {"enabled": True, "runs": 200},
    },
}, solc_version="0.8.20")

c = compiled["contracts"]["SupplyChain.sol"]["SupplyChain"]
abi, bytecode = c["abi"], c["evm"]["bytecode"]["object"]

pathlib.Path("contracts/build").mkdir(parents=True, exist_ok=True)
pathlib.Path("contracts/build/abi.json").write_text(json.dumps(abi))

w3 = Web3(Web3.HTTPProvider(os.getenv("WEB3_PROVIDER_URI", "http://localhost:8545")))
acct = w3.eth.accounts[0]
Contract = w3.eth.contract(abi=abi, bytecode=bytecode)
tx = Contract.constructor().transact({"from": acct})
receipt = w3.eth.wait_for_transaction_receipt(tx)
print("CONTRACT_ADDRESS=" + receipt.contractAddress)
print("ADMIN_PRIVATE_KEY=0x... (set from ganache output)")
