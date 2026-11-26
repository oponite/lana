//! Lana bytecode: the LABC v2 binary format, loader, verifier, and
//! disassembler, mirroring the C11 implementation in `6aacbde2f67f:vm/c/bytecode.c`.
//!
//! This crate is the first stage of the Rust runtime boundary: it must accept
//! exactly the chunks the C11 loader accepts and reject exactly the chunks it
//! rejects, so that differential conformance can compare the two byte-for-byte.

pub mod assembler;
pub mod chunk;
pub mod disassembler;
pub mod encoder;
pub mod error;
pub mod loader;
pub mod objects;
pub mod opcode;
pub mod value;
pub mod verifier;

pub use assembler::assemble;
pub use chunk::{Chunk, Function, Instruction};
pub use disassembler::format_g;
pub use error::{LanaError, LanaErrorInfo};
pub use opcode::OpCode;
pub use value::{Value, ValueType};

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid chunk: one constant, one function, and a
    /// LOAD_CONST + HALT program.
    fn sample_chunk() -> Chunk {
        let mut chunk = Chunk::new(opcode::LABC_VERSION, 0);
        chunk.constants.push(Value::Number(42.0));
        chunk.functions.push(Function {
            name: "main".to_string(),
            entry: 0,
            register_count: 1,
            arity: 0,
        });
        chunk
            .code
            .push(Instruction::new(OpCode::LoadConst, 0, 0, 0, 0, 1));
        chunk
            .code
            .push(Instruction::new(OpCode::Halt, 0, 0, 0, 0, 2));
        chunk
    }

    #[test]
    fn encoded_chunk_round_trips_through_loader() {
        let chunk = sample_chunk();
        assert_eq!(loader::load(&encoder::encode(&chunk)).unwrap(), chunk);
    }

    #[test]
    fn verify_accepts_valid_chunk() {
        let chunk = sample_chunk();
        assert!(verifier::verify(&chunk).is_ok());
    }

    #[test]
    fn verify_rejects_bad_entry() {
        let mut chunk = sample_chunk();
        chunk.entry = 99;
        let error = verifier::verify(&chunk).unwrap_err();
        assert_eq!(error.code, LanaError::Format);
    }

    #[test]
    fn verify_rejects_register_out_of_range() {
        let mut chunk = sample_chunk();
        chunk.code[0] = Instruction::new(OpCode::LoadConst, 300, 0, 0, 0, 1);
        let error = verifier::verify(&chunk).unwrap_err();
        assert_eq!(error.code, LanaError::Register);
    }

    #[test]
    fn verify_rejects_constant_out_of_range() {
        let mut chunk = sample_chunk();
        chunk.code[0] = Instruction::new(OpCode::LoadConst, 0, 0, 0, 7, 1);
        let error = verifier::verify(&chunk).unwrap_err();
        assert_eq!(error.code, LanaError::Constant);
    }

    #[test]
    fn verify_rejects_unknown_opcode() {
        let mut chunk = sample_chunk();
        chunk.code[0] = Instruction::new(OpCode::Count, 0, 0, 0, 0, 1);
        let error = verifier::verify(&chunk).unwrap_err();
        assert_eq!(error.code, LanaError::Opcode);
    }

    #[test]
    fn verifier_rejects_overflowing_register_range() {
        let mut chunk = Chunk::new(opcode::LABC_VERSION, 0);
        chunk
            .code
            .push(Instruction::new(OpCode::HostCall, 0, 0, 0, u32::MAX, 1));
        assert_eq!(
            verifier::verify(&chunk).unwrap_err().code,
            LanaError::Register
        );
    }

    #[test]
    fn verifier_accepts_finite_host_ids() {
        let mut chunk = sample_chunk();
        for id in 192..=201 {
            chunk.code[0] = Instruction::new(OpCode::HostCall, 0, id, 0, 0, 1);
            assert!(verifier::verify(&chunk).is_ok(), "host id {id}");
        }
        for id in 202..=205 {
            chunk.code[0] = Instruction::new(OpCode::HostCall, 0, id, 0, 0, 1);
            assert!(verifier::verify(&chunk).is_ok());
        }
        for id in [206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217] {
            chunk.code[0] = Instruction::new(OpCode::HostCall, 0, id, 0, 0, 1);
            assert!(verifier::verify(&chunk).is_ok());
        }
        chunk.code[0] = Instruction::new(OpCode::HostCall, 0, 219, 0, 0, 1);
        assert!(verifier::verify(&chunk).is_ok());
        chunk.code[0] = Instruction::new(OpCode::HostCall, 0, 218, 0, 0, 1);
        assert!(verifier::verify(&chunk).is_ok());
        chunk.code[0] = Instruction::new(OpCode::HostCall, 0, 220, 0, 0, 1);
        assert!(verifier::verify(&chunk).is_ok());
        chunk.code[0] = Instruction::new(OpCode::HostCall, 0, 221, 0, 0, 1);
        assert!(verifier::verify(&chunk).is_ok());
        {
            chunk.code[0] = Instruction::new(OpCode::HostCall, 0, 222, 0, 0, 1);
            assert!(verifier::verify(&chunk).is_ok());
            for id in 223..=232 {
                chunk.code[0] = Instruction::new(OpCode::HostCall, 0, id, 0, 0, 1);
                assert!(verifier::verify(&chunk).is_ok(), "host id {id}");
            }
            let id = 233;
            chunk.code[0] = Instruction::new(OpCode::HostCall, 0, id, 0, 0, 1);
            assert_eq!(
                verifier::verify(&chunk).unwrap_err().code,
                LanaError::Format
            );
        }
    }

    #[test]
    fn verifier_rejects_opcodes_introduced_after_the_chunk_version() {
        let mut chunk = sample_chunk();
        chunk.version = opcode::LABC_VERSION_3;
        chunk.code[0] = Instruction::new(OpCode::Async, 0, 0, 0, 0, 1);
        assert_eq!(
            verifier::verify(&chunk).unwrap_err().code,
            LanaError::Opcode
        );

        chunk.version = opcode::LABC_VERSION_4;
        chunk.code[0] = Instruction::new(OpCode::DistributionBuild, 0, 0, 0, 0, 1);
        assert_eq!(
            verifier::verify(&chunk).unwrap_err().code,
            LanaError::Opcode
        );
    }

    #[test]
    fn verify_rejects_bad_jump_target() {
        let mut chunk = sample_chunk();
        chunk.code[0] = Instruction::new(OpCode::Jump, 0, 0, 0, 99, 1);
        let error = verifier::verify(&chunk).unwrap_err();
        assert_eq!(error.code, LanaError::Jump);
    }

    #[test]
    fn verify_rejects_invalid_state_new() {
        let mut chunk = sample_chunk();
        chunk.constants.push(Value::Number(1.5)); // p > 1
        chunk.code[0] = Instruction::new(OpCode::StateNew, 0, 1, 0, 0, 1);
        let error = verifier::verify(&chunk).unwrap_err();
        assert_eq!(error.code, LanaError::InvalidState);
    }

    #[test]
    fn disassemble_matches_c11_format() {
        let chunk = sample_chunk();
        let text = disassembler::disassemble(&chunk);
        assert!(text.starts_with("LABC v2 entry=0 constants=1 functions=1 instructions=2\n"));
        assert!(text.contains("LOAD_CONST"));
        assert!(text.contains("; line 1"));
    }

    /// Serialize a LABC header (magic + version + counts + entry) to bytes.
    fn header_bytes(constants: u32, functions: u32, instructions: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"LABC");
        bytes.extend_from_slice(&opcode::LABC_VERSION.to_le_bytes());
        bytes.extend_from_slice(&constants.to_le_bytes());
        bytes.extend_from_slice(&functions.to_le_bytes());
        bytes.extend_from_slice(&instructions.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // entry
        bytes
    }

    #[test]
    fn loader_rejects_trailing_bytes() {
        let mut valid = header_bytes(0, 0, 1);
        valid.push(OpCode::Halt as u8);
        valid.extend_from_slice(&[0; 20]);
        assert!(loader::load(&valid).is_ok());

        // The C11 loader rejects any byte after the last instruction.
        let mut trailing = valid.clone();
        trailing.push(0x00);
        let error = loader::load(&trailing).unwrap_err();
        assert_eq!(error.code, LanaError::Format);
    }

    #[test]
    fn loader_verifies_unknown_opcodes_and_preserves_error_order() {
        let mut bytes = header_bytes(0, 0, 1);
        bytes.push(0x9e);
        bytes.extend_from_slice(&[0; 20]);
        let error = loader::load(&bytes).unwrap_err();
        assert_eq!(
            (error.code, error.ip, error.opcode),
            (LanaError::Opcode, 0, 0x9e)
        );
        assert_eq!(error.message, "unknown opcode 158");

        bytes[20] = 1; // Invalid entry is checked before the opcode.
        assert_eq!(loader::load(&bytes).unwrap_err().code, LanaError::Format);
        bytes[20] = 0;
        bytes.pop(); // Incomplete decoding is also a format error.
        assert_eq!(loader::load(&bytes).unwrap_err().code, LanaError::Format);
        assert_eq!(
            loader::load(&header_bytes(0, 0, 0)).unwrap_err().code,
            LanaError::Format
        );
    }

    #[test]
    fn loader_rejects_long_function_name() {
        // C11 caps function names at 1,000,000 bytes (string constants are
        // capped separately at 10,000,000). The length field alone triggers the
        // rejection before any name bytes are read.
        let mut bytes = header_bytes(0, 1, 0);
        bytes.extend_from_slice(&1_000_001u32.to_le_bytes());
        let error = loader::load(&bytes).unwrap_err();
        assert_eq!(error.code, LanaError::Format);
    }
}
