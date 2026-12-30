// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract ShipmentEventRegistry {
    address public owner;

    struct RecordedEvent {
        uint256 shipmentId;
        uint256 sequenceNumber;
        bytes32 eventHash;
        uint256 recordedAt;
        bool exists;
    }

    mapping(uint256 => uint256) public lastSequence;
    mapping(bytes32 => RecordedEvent) private events;

    event ShipmentEventRecorded(
        uint256 indexed shipmentId,
        uint256 indexed sequenceNumber,
        bytes32 eventHash,
        uint256 timestamp
    );

    modifier onlyOwner() {
        require(msg.sender == owner, "Only owner");
        _;
    }

    constructor() {
        owner = msg.sender;
    }

    function recordEvent(
        uint256 shipmentId,
        uint256 sequenceNumber,
        bytes32 eventHash
    ) external onlyOwner {
        require(eventHash != bytes32(0), "Empty hash");
        require(sequenceNumber == lastSequence[shipmentId] + 1, "Invalid sequence");

        bytes32 key = keccak256(abi.encodePacked(shipmentId, sequenceNumber));
        require(!events[key].exists, "Duplicate event");

        lastSequence[shipmentId] = sequenceNumber;
        events[key] = RecordedEvent(
            shipmentId,
            sequenceNumber,
            eventHash,
            block.timestamp,
            true
        );

        emit ShipmentEventRecorded(shipmentId, sequenceNumber, eventHash, block.timestamp);
    }

    function verifyEvent(
        uint256 shipmentId,
        uint256 sequenceNumber,
        bytes32 expectedHash
    ) external view returns (bool) {
        bytes32 key = keccak256(abi.encodePacked(shipmentId, sequenceNumber));
        RecordedEvent memory rec = events[key];
        return rec.exists && rec.eventHash == expectedHash;
    }
}
