// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract SupplyChain {
    struct Product {
        string serial;
        string metadataHash;
        address currentOwner;
        string status;
        uint256 updatedAt;
        bool exists;
    }

    mapping(string => Product) private products;
    mapping(string => address[]) private ownershipHistory;
    mapping(bytes32 => bool) public anchoredHashes;   // ML artifact anchors

    event ProductRegistered(string indexed serial, address indexed owner, string metadataHash, uint256 ts);
    event ProductTransferred(string indexed serial, address indexed from, address indexed to, string status, uint256 ts);
    event ArtifactAnchored(bytes32 indexed hash, string kind, uint256 ts);

    function registerProduct(string memory _serial, string memory _metadataHash) external {
        require(!products[_serial].exists, "Duplicate serial");
        require(bytes(_metadataHash).length > 0, "Empty hash");
        products[_serial] = Product(_serial, _metadataHash, msg.sender, "Manufactured", block.timestamp, true);
        ownershipHistory[_serial].push(msg.sender);
        emit ProductRegistered(_serial, msg.sender, _metadataHash, block.timestamp);
    }

    function transferProduct(string memory _serial, address _newOwner, string memory _status) external {
        Product storage p = products[_serial];
        require(p.exists, "Not found");
        require(p.currentOwner == msg.sender, "Not owner");
        p.currentOwner = _newOwner;
        p.status = _status;
        p.updatedAt = block.timestamp;
        ownershipHistory[_serial].push(_newOwner);
        emit ProductTransferred(_serial, msg.sender, _newOwner, _status, block.timestamp);
    }

    function anchorArtifact(bytes32 _hash, string memory _kind) external {
        require(!anchoredHashes[_hash], "Already anchored");
        anchoredHashes[_hash] = true;
        emit ArtifactAnchored(_hash, _kind, block.timestamp);
    }

    function getProduct(string memory _serial) external view returns (Product memory) {
        return products[_serial];
    }

    function getOwnershipHistory(string memory _serial) external view returns (address[] memory) {
        return ownershipHistory[_serial];
    }
}
