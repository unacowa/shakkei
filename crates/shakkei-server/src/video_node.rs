//! What the session's video nodes in `PipeWire`, cameras and shared windows, have in common.

use anyhow::Result;
use pipewire::spa::param::ParamType;
use pipewire::spa::pod::serialize::PodSerializer;
use pipewire::spa::pod::{ChoiceValue, Object, Property, Value};
use pipewire::spa::sys;
use pipewire::spa::utils::{Choice, ChoiceEnum, ChoiceFlags, SpaTypes};

pub(crate) fn serialize(object: Object) -> Result<Vec<u8>> {
    let written =
        PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &Value::Object(object));
    let (cursor, _) =
        written.map_err(|e| anyhow::anyhow!("failed to serialize a SPA pod: {e:?}"))?;
    Ok(cursor.into_inner())
}

/// Buffers in shared memory, each for a picture of `size` bytes in rows of `stride`.
pub(crate) fn picture_buffers(size: i32, stride: i32) -> Object {
    let int = |key, value| Property::new(key, Value::Int(value));
    let choice = |key, value| {
        let choice = Choice(ChoiceFlags::empty(), value);
        Property::new(key, Value::Choice(ChoiceValue::Int(choice)))
    };
    Object {
        type_: SpaTypes::ObjectParamBuffers.as_raw(),
        id: ParamType::Buffers.as_raw(),
        properties: vec![
            choice(
                sys::SPA_PARAM_BUFFERS_buffers,
                ChoiceEnum::Range {
                    default: 4,
                    min: 2,
                    max: 16,
                },
            ),
            int(sys::SPA_PARAM_BUFFERS_blocks, 1),
            int(sys::SPA_PARAM_BUFFERS_size, size),
            int(sys::SPA_PARAM_BUFFERS_stride, stride),
            choice(
                sys::SPA_PARAM_BUFFERS_dataType,
                ChoiceEnum::Flags {
                    default: (1 << sys::SPA_DATA_MemFd) | (1 << sys::SPA_DATA_MemPtr),
                    flags: vec![],
                },
            ),
        ],
    }
}
