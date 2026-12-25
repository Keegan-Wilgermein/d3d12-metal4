//! `D3D12GetDebugInterface`: the debug layer is accepted and does nothing. Doors' own checks
//! are `DOORS_D3D12_LOG`.

use crate::Call;
use crate::com::{self, Guid, Kind, hr};
use crate::generated as g;

static IIDS: [Guid; 6] =
    [g::IID_ID3D12DEBUG, g::IID_ID3D12DEBUG1, g::IID_ID3D12DEBUG2, g::IID_ID3D12DEBUG3, g::IID_ID3D12DEBUG4, g::IID_ID3D12DEBUG5];

static DRED_IIDS: [Guid; 2] = [g::IID_ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS, g::IID_ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS1];

pub fn get_interface(c: &mut Call) -> u64 {
    if com::iid(c.args[0]).is_some_and(|i| DRED_IIDS.contains(&i)) {
        // Device-removed data settings: accepted; Doors' own reports are its breadcrumbs.
        return com::make(g::VTBL_ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS1, Kind::Debug, &DRED_IIDS, None, (), c.args[0], c.args[1]);
    }
    let obj = com::create(g::VTBL_ID3D12DEBUG5, Kind::Debug, &IIDS, None, ());
    // SAFETY: just created.
    let header = unsafe { &(*obj).header };
    let result = com::query(header, c.args[0], c.args[1]);
    com::release(header);
    result
}

pub fn method(index: usize, _c: &mut Call) -> Option<u64> {
    match index {
        g::ID3D12DEBUG_ENABLEDEBUGLAYER
        | g::ID3D12DEBUG3_SETENABLEGPUBASEDVALIDATION
        | g::ID3D12DEBUG3_SETENABLESYNCHRONIZEDCOMMANDQUEUEVALIDATION
        | g::ID3D12DEBUG3_SETGPUBASEDVALIDATIONFLAGS
        | g::ID3D12DEBUG4_DISABLEDEBUGLAYER
        | g::ID3D12DEBUG5_SETENABLEAUTONAME
        | g::ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS_SETAUTOBREADCRUMBSENABLEMENT
        | g::ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS_SETPAGEFAULTENABLEMENT
        | g::ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS_SETWATSONDUMPENABLEMENT
        | g::ID3D12DEVICEREMOVEDEXTENDEDDATASETTINGS1_SETBREADCRUMBCONTEXTENABLEMENT => {
            doors_d3d12::trace!("{} (no-op)", g::NAMES[index]);
            Some(0)
        }
        _ => None,
    }
}

const _: Kind = Kind::Debug;
const _: u64 = hr::S_OK;
