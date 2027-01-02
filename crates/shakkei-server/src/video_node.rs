//! What the session's video nodes in `PipeWire`, cameras and what is shared, have in common.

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

/// Buffers for pictures in memory of one of the `types`, with the bytes of a picture and of one
/// of its rows where the side that does not allocate them has to know.
pub(crate) fn picture_buffers(types: &[u32], layout: Option<(i32, i32)>) -> Object {
    let int = |key, value| Property::new(key, Value::Int(value));
    let choice = |key, value| {
        let choice = Choice(ChoiceFlags::empty(), value);
        Property::new(key, Value::Choice(ChoiceValue::Int(choice)))
    };
    let mut properties = vec![
        choice(
            sys::SPA_PARAM_BUFFERS_buffers,
            ChoiceEnum::Range {
                default: 4,
                min: 2,
                max: 16,
            },
        ),
        int(sys::SPA_PARAM_BUFFERS_blocks, 1),
        choice(
            sys::SPA_PARAM_BUFFERS_dataType,
            ChoiceEnum::Flags {
                default: types.iter().fold(0, |types, one| types | 1 << one),
                flags: vec![],
            },
        ),
    ];
    if let Some((size, stride)) = layout {
        properties.push(int(sys::SPA_PARAM_BUFFERS_size, size));
        properties.push(int(sys::SPA_PARAM_BUFFERS_stride, stride));
    }
    Object {
        type_: SpaTypes::ObjectParamBuffers.as_raw(),
        id: ParamType::Buffers.as_raw(),
        properties,
    }
}
