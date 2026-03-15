import json
from web3 import Web3
import solcx

try:
    solcx.install_solc('0.8.0')
except Exception as e:
    print("Warning: ", e)

# 1. Connect to Ganache
w3 = Web3(Web3.HTTPProvider('http://127.0.0.1:7545'))
w3.eth.default_account = w3.eth.accounts[0] # Use the first Ganache account

# 2. Compile the Solidity Contract
with open("contracts/ClaimRegistry.sol", "r") as file:
    contract_source = file.read()

compiled_sol = solcx.compile_standard({
    "language": "Solidity",
    "sources": {"ClaimRegistry.sol": {"content": contract_source}},
    "settings": {"outputSelection": {"*": {"*": ["abi", "metadata", "evm.bytecode", "evm.sourceMap"]}}}
}, solc_version="0.8.0")

# 3. Extract ABI and Bytecode
bytecode = compiled_sol['contracts']['ClaimRegistry.sol']['ClaimRegistry']['evm']['bytecode']['object']
abi = compiled_sol['contracts']['ClaimRegistry.sol']['ClaimRegistry']['abi']

# 4. Deploy the Contract
ClaimRegistry = w3.eth.contract(abi=abi, bytecode=bytecode)
tx_hash = ClaimRegistry.constructor().transact()
tx_receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

print(f"Contract Deployed at Address: {tx_receipt.contractAddress}")

# Save the ABI and Address for the backend to use
with open("app/utils/contract_info.json", "w") as f:
    json.dump({"address": tx_receipt.contractAddress, "abi": abi}, f)
