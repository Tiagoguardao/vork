#include "path_queue_tail.slang"

enum PathColumn : uint { PATH_FIXED_COLUMNS, PATH_PROCEDURAL_COLUMNS, VORK_PATH_TAIL_COLUMNS, End }


// The work ordinal owns its slot until all terminal results have been consumed.
struct PathWorkItem {
    uint ordinal;
    float3 origin;
    float3 direction;
    float maximum;
    float3 throughput;
    uint rng;
    uint event;
    uint light_groups;
    uint depth;
    uint3 lobe_depth; // diffuse, glossy and transmission interactions already taken
};

// The fixed transport prefix precedes the optional slot columns and queues.
// All clients use the same structure of arrays in the live path pool.
uint work_column(PathColumn column, uint capacity, uint slot) {
    return PATH_FIXED_HEADER_WORDS + uint(column)*capacity + slot;
}

// A vector reserves three columns of capacity words. Queue entries carry
// the original slot, so keep that slot's components together after sorting.
uint work_vector_address(uint column_start, uint slot) {
    return column_start + 3u * slot;
}

float3 load_work_vector(RWStructuredBuffer<uint> pool, uint column_start, uint slot) {
    let at = work_vector_address(column_start, slot);
    return asfloat(uint3(pool[at], pool[at+1u], pool[at+2u]));
}

void store_work_vector(RWStructuredBuffer<uint> pool, uint column_start, uint slot, float3 value) {
    let at = work_vector_address(column_start, slot);
    for (uint component=0u; component<3u; ++component)
        pool[at+component] = asuint(value[component]);
}

// One 8-bit count per interaction class (max bounces <= 255), in one 32-bit pool column.
uint4 load_work_depths(RWStructuredBuffer<uint> pool,uint capacity,uint slot) {
    uint packed=pool[work_column(PathColumn.BounceDepths,capacity,slot)];
    return uint4(packed&0xffu,(packed>>8u)&0xffu,(packed>>16u)&0xffu,packed>>24u);
}
void store_work_depths(RWStructuredBuffer<uint> pool,uint capacity,uint slot,uint4 depths) {
    uint4 d=min(depths,uint4(255u));
    pool[work_column(PathColumn.BounceDepths,capacity,slot)]=d.x|(d.y<<8u)|(d.z<<16u)|(d.w<<24u);
}
void store_work_transport(RWStructuredBuffer<uint> pool, uint capacity, PathWorkItem work) {
    let slot = work.ordinal;
    store_work_vector(pool, work_column(PathColumn.OriginX,capacity,0u), slot, work.origin);
    store_work_vector(pool, work_column(PathColumn.DirectionX,capacity,0u), slot, work.direction);
    store_work_vector(pool, work_column(PathColumn.ThroughputR,capacity,0u), slot, work.throughput);
    store_work_vector(pool, work_column(PathColumn.RadianceR,capacity,0u), slot, float3(0.));
    pool[work_column(PathColumn.Maximum,capacity,slot)] = asuint(work.maximum);
    pool[work_column(PathColumn.Rng,capacity,slot)] = work.rng;
    pool[work_column(PathColumn.RayEvent,capacity,slot)] = work.event;
    pool[work_column(PathColumn.LightGroups,capacity,slot)] = work.light_groups;
    store_work_depths(pool,capacity,slot,uint4(work.depth,work.lobe_depth));
    pool[work_column(PathColumn.TransparentCount,capacity,slot)] = 0u;
    pool[work_column(PathColumn.PreviousPdf,capacity,slot)] = 0u;
}

static const uint work_has_procedural_shift=0u, work_has_solids_shift=1u, work_has_medium_shift=2u, work_has_interior_shift=3u;
struct PathWorkAdmission {
    uint capacity;
    uint header;
    uint optional_end;
    uint medium_end;
    uint features; // procedural hits, solids, medium, interior medium
    uint medium_word(uint column,uint slot) {
        let owner=uint((features&(1u<<work_has_interior_shift))!=0u && column<MediumColumn.LightPoints);
        return medium_end-(MediumColumn.Count+owner-column)*capacity+slot;
    }
    void initialize(RWStructuredBuffer<uint> pool,PathWorkItem work,uint film_flags,
            bool environment_weight,float film_measure,bool write_measure) {
        let slot=work.ordinal;
        store_work_transport(pool,capacity,work);
        pool[optional_end-capacity+slot]=asuint(1.);
        pool[work_column(PathColumn.FilmFlags,capacity,slot)]=film_flags;
        if((features&(1u<<work_has_procedural_shift))!=0u) {
            pool[work_column(PathColumn.SampleSeed,capacity,slot)]=work.rng;
            let at=work_column(PathColumn.PointWorldZ,capacity,0u)+capacity+PATH_GAUSSIAN_SOURCE_PLANES*slot;
            pool[at]=~0u;
            pool[at+1u]=~0u;
        }
        let solid=(features&(1u<<work_has_solids_shift))!=0u;
        if(solid) {
            pool[work_column(PathColumn.OpticalCount,capacity,slot)]=0u;
            pool[work_column(PathColumn.Interface,capacity,slot)]=0u;
            pool[work_column(PathColumn.CameraIor,capacity,slot)]=asuint(1.);
        }
        if((features&(1u<<work_has_medium_shift))!=0u) {
            pool[medium_word(MediumColumn.VolumeDepth,slot)]=0u;
            if(write_measure) pool[medium_word(MediumColumn.FilmMeasure,slot)]=asuint(film_measure);
            if(environment_weight) for(uint k=0u;k<3u;++k) pool[medium_word(MediumColumn.EnvironmentWeight+k,slot)]=asuint(1.);
        }
    }
    void enqueue(RWStructuredBuffer<uint> pool,uint slot,bool solid) {
        uint first=0u;
        let count=WaveActiveCountBits(true);
        if(WaveIsFirstLane()) {
            InterlockedAdd(pool[header+(solid ? PATH_QUEUE_CAMERA_BOUNDARY : PATH_QUEUE_CLOSEST)],count,first);
        }
#ifdef VORK_METAL
        let lane=WavePrefixSum(1u);
#else
        let lane=WavePrefixCountBits(true);
#endif
        let destination=WaveReadLaneFirst(first)+lane;
        pool[work_column(solid ? PathColumn.CameraBoundarySlots : PathColumn.ClosestSlots,capacity,destination)]=slot;
    }
};
