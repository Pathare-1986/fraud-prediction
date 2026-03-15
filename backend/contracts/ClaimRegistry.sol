// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract ClaimRegistry {
    // Mapping from Claim ID (string) to the stored SHA-256 hash (string)
    mapping(string => string) private claimHashes;
    
    // Event emitted when a new claim hash is registered
    event HashRegistered(string claimId, string claimHash, uint256 timestamp);

    // Function to store a claim hash
    function registerClaim(string memory _claimId, string memory _claimHash) public {
        // Ensure a hash isn't overwritten for an existing claim
        require(bytes(claimHashes[_claimId]).length == 0, "Claim ID already exists");
        
        claimHashes[_claimId] = _claimHash;
        emit HashRegistered(_claimId, _claimHash, block.timestamp);
    }

    // Function to retrieve a stored claim hash
    function getClaimHash(string memory _claimId) public view returns (string memory) {
        return claimHashes[_claimId];
    }
}
