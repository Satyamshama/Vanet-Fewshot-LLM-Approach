"""
Security mechanisms for VANET
"""

import hashlib
import hmac
from typing import Optional
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
from ..core.message import Message
from ..utils.logger import get_logger

logger = get_logger(__name__)


class SecurityManager:
    """Security manager for VANET"""
    
    def __init__(self):
        # Generate or load keys
        self.private_key = None
        self.public_key = None
        self._generate_keys()
    
    def _generate_keys(self):
        """Generate RSA key pair"""
        try:
            self.private_key = rsa.generate_private_key(
                public_exponent=65537,
                key_size=2048,
                backend=default_backend()
            )
            self.public_key = self.private_key.public_key()
            logger.info("Generated RSA key pair")
        except Exception as e:
            logger.error(f"Failed to generate keys: {e}")
    
    def sign_message(self, message: Message) -> Optional[str]:
        """Sign message with private key"""
        if not self.private_key:
            return None
        
        try:
            # Create message digest
            message_data = f"{message.message_id}{message.sender_id}{message.timestamp}".encode()
            signature = self.private_key.sign(
                message_data,
                padding.PKCS1v15(),
                hashes.SHA256()
            )
            return signature.hex()
        except Exception as e:
            logger.error(f"Failed to sign message: {e}")
            return None
    
    def verify_signature(
        self,
        message: Message,
        signature: str,
        public_key
    ) -> bool:
        """Verify message signature"""
        try:
            message_data = f"{message.message_id}{message.sender_id}{message.timestamp}".encode()
            public_key.verify(
                bytes.fromhex(signature),
                message_data,
                padding.PKCS1v15(),
                hashes.SHA256()
            )
            return True
        except Exception as e:
            logger.warning(f"Signature verification failed: {e}")
            return False
    
    def calculate_hmac(self, message: Message, key: bytes) -> str:
        """Calculate HMAC for message integrity"""
        message_data = message.to_json().encode()
        h = hmac.new(key, message_data, hashlib.sha256)
        return h.hexdigest()
    
    def verify_hmac(self, message: Message, hmac_value: str, key: bytes) -> bool:
        """Verify HMAC"""
        calculated_hmac = self.calculate_hmac(message, key)
        return hmac.compare_digest(calculated_hmac, hmac_value)
    
    def encrypt_payload(self, payload: bytes, key: bytes) -> bytes:
        """Encrypt payload using AES"""
        try:
            # Generate IV
            iv = b'\x00' * 16  # In production, use random IV
            
            cipher = Cipher(
                algorithms.AES(key),
                modes.CBC(iv),
                backend=default_backend()
            )
            encryptor = cipher.encryptor()
            
            # Pad payload to block size
            pad_length = 16 - (len(payload) % 16)
            padded_payload = payload + bytes([pad_length] * pad_length)
            
            encrypted = encryptor.update(padded_payload) + encryptor.finalize()
            return encrypted
        except Exception as e:
            logger.error(f"Encryption failed: {e}")
            return payload
    
    def decrypt_payload(self, encrypted_payload: bytes, key: bytes) -> bytes:
        """Decrypt payload using AES"""
        try:
            iv = b'\x00' * 16  # In production, use stored IV
            
            cipher = Cipher(
                algorithms.AES(key),
                modes.CBC(iv),
                backend=default_backend()
            )
            decryptor = cipher.decryptor()
            
            decrypted = decryptor.update(encrypted_payload) + decryptor.finalize()
            
            # Remove padding
            pad_length = decrypted[-1]
            return decrypted[:-pad_length]
        except Exception as e:
            logger.error(f"Decryption failed: {e}")
            return encrypted_payload

