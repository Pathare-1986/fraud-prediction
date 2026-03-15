import hashlib
import json
import os
from web3 import Web3

# Provide default mock values in case the user hasn't started Ganache or deployed the contract yet
contract_info = {"address": "0x0000000000000000000000000000000000000000", "abi": []}
contract_info_path = os.path.join(os.path.dirname(__file__), "contract_info.json")

try:
    with open(contract_info_path, "r") as f:
        contract_info = json.load(f)
except FileNotFoundError:
    print(f"Warning: {contract_info_path} not found. Blockchain integration may not work.")
except json.JSONDecodeError:
    print(f"Warning: {contract_info_path} is invalid JSON.")

try:
    w3 = Web3(Web3.HTTPProvider('http://127.0.0.1:7545'))
    # Set default account if Ganache is running and accounts are available
    if w3.is_connected() and len(w3.eth.accounts) > 0:
        w3.eth.default_account = w3.eth.accounts[0]
        contract = w3.eth.contract(address=contract_info["address"], abi=contract_info["abi"])
    else:
        w3 = None
        contract = None
except Exception as e:
    print(f"Failed to connect to blockchain: {e}")
    w3 = None
    contract = None

def generate_claim_hash(claim_data: dict) -> str:
    """
    Creates a deterministic SHA-256 hash of the claim data.
    """
    # Exclude dynamic fields like '_id', 'id', 'created_at', 'blockchain_tx_id', 'blockchain_hash'
    data_to_hash = {
        "user_id": str(claim_data.get("user_id") or claim_data.get("user_email") or ""),
        "claim_amount": claim_data.get("claim_amount"),
        "claim_type": claim_data.get("claim_type") or claim_data.get("PolicyType", "General"),
        "policy_number": claim_data.get("policy_number") or claim_data.get("PolicyNumber") or "",
        "fraud_score": claim_data.get("fraud_score") or claim_data.get("hybrid_score") or 0.0
    }
    
    json_string = json.dumps(data_to_hash, sort_keys=True)
    return hashlib.sha256(json_string.encode()).hexdigest()

def store_hash_on_blockchain(claim_id: str, claim_hash: str) -> str:
    """
    Sends the hash to the smart contract and returns the transaction ID.
    Returns 'mock_tx_id' if blockchain is disconnected.
    """
    if contract is None or w3 is None or not w3.is_connected():
        print("Blockchain is disconnected. Returning mock tx.")
        return "mock_tx_id_" + claim_hash[:10]
        
    try:
        tx_hash = contract.functions.registerClaim(str(claim_id), claim_hash).transact()
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
        return receipt.transactionHash.hex()
    except Exception as e:
        print(f"Blockchain Transaction Failed: {e}")
        return None

def verify_claim_tampering(claim_id: str, current_claim_data: dict) -> bool:
    """
    Recomputes the hash and compares it to the blockchain.
    """
    current_hash = generate_claim_hash(current_claim_data)
    
    if contract is None or w3 is None or not w3.is_connected():
        print("Blockchain is disconnected. Assuming intact for dev, or verify DB hash.")
        return current_hash == current_claim_data.get("blockchain_hash")
        
    try:
        stored_blockchain_hash = contract.functions.getClaimHash(str(claim_id)).call()
        if not stored_blockchain_hash:
            return False
            
        return current_hash == stored_blockchain_hash
    except Exception as e:
        print(f"Blockchain Verification Error: {e}")
        return False
