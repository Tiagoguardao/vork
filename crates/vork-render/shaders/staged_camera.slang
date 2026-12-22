import loop_bound;
#ifdef VORK_PATH_SAMPLING_CONTEXT
// Separable Blackman–Harris inverse CDF, prepared once on the host.
float path_filter_offset(float u) {
    let t=clamp(u,0.,1.)*float(REG_PATH_FILTER_INTERVALS);
    let i=min(uint(t),REG_PATH_FILTER_INTERVALS-1u);
    let a=asfloat(path_words[path_settings.limits.y+i]);
    let j=i+1u;
    let b=asfloat(path_words[path_settings.limits.y+j]);
    return lerp(a,b,t-float(i));
}
#if defined(VORK_MEDIUM_PUNCTUAL_LIGHTS) && !defined(VORK_CAMERA_ENVIRONMENT) && !defined(VORK_PROPAGATION)
#define VORK_MEDIUM_FILM_GUIDE
#endif
#if defined(VORK_MEDIUM_FILM_GUIDE) || defined(VORK_QUEUED_PATH)
// Invert the actual piecewise-linear film sampler so its original measure is
// uniform in the square where the proposal is evaluated.
float path_filter_quantile(float offset) {
    uint lo=0u,hi=REG_PATH_FILTER_INTERVALS;
    for(uint comparisons=0u;;comparisons++) {
        if(!(hi-lo>1u)) break;
        if(loop_exhausted(comparisons,REG_U32_SEARCH_STEPS,REG_LOOP_SITE_FILTER_SEARCH)) return 0.;
        let mid=lo+(hi-lo)/2u;
        if(asfloat(path_words[path_settings.limits.y+mid])<offset) lo=mid;
        else hi=mid;
    }
    let a=asfloat(path_words[path_settings.limits.y+lo]);
    let b=asfloat(path_words[path_settings.limits.y+hi]);
    return (float(lo)+(offset-a)/(b-a))/float(REG_PATH_FILTER_INTERVALS);
}

bool medium_film_centre(uint i,uint2 pixel,float2 size,float3 eye,float2 focus,out float2 centre) {
    centre=float2(0.);
    let l=lights[i];
    if((l.position.w!=1. && l.position.w!=2.) || l.params.y!=0.
        || (l.shadow_offsets[REG_LIGHT_CONTRIBUTION_WORD]&REG_RAY_VOLUME)==0u) return false;
    let clip=camera_world_clip(l.position.xyz-eye,frame);
    if(clip.w<=0.) return false;
    let ndc=clip.xy/clip.w-frame.camera_sample.xy+focus;
    let delta=(ndc*float2(.5,-.5)+.5)*size-(float2(pixel)+.5);
    let radius=asfloat(path_words[path_settings.limits.y+REG_PATH_FILTER_INTERVALS]);
    if(any(abs(delta)>=float2(radius))) return false;
    centre=float2(path_filter_quantile(delta.x),path_filter_quantile(delta.y));
    return all(centre>float2(0.)) && all(centre<float2(1.));
}
float medium_film_radius(float2 u,float2 centre) {
    let d=u-centre;
    let axis=select(d>float2(0.),d/(1.-centre),-d/centre);
    return max(axis.x,axis.y);
}
void medium_film_sample(uint2 pixel,float2 size,inout float2 u,float3 eye,float2 focus,PathSampler sampler,inout float film_measure) {
    uint matches=0u;
    var rng=pixel_hash(sampler.seed^pixel_hash(sampler.index)^0xd1b54a35u);
    var centre=float2(0.);
    for(uint i=0u;i<uint(frame_light_count(frame));i++) {
        float2 candidate;
        if(medium_film_centre(i,pixel,size,eye,focus,candidate)) {
            matches++;
            if(matches==1u || path_random(rng)*float(matches)<1.) {
                centre=candidate;
            }
        }
    }
    if(matches==0u) return;
    let m=medium_film_radius(u,centre);
    // The radial CDF is (r+r²)/2. The area Jacobian vanishes at the
    // source, cancelling the 1/r single-scatter line integral.
    let scale=4.*m/(1.+sqrt(1.+8.*m*m));
    let r=m*scale;
    u=centre+scale*(u-centre);
    film_measure=4.*r/(1.+2.*r);
    if(matches>1u) {
        // The marginal density covers every source in the filter even on
        // samples drawn about a different centre.
        var reciprocal_sum=0.;
        for(uint i=0u;i<uint(frame_light_count(frame));i++) {
            float2 candidate;
            if(medium_film_centre(i,pixel,size,eye,focus,candidate)) {
                let radius=medium_film_radius(u,candidate);
                if(radius==0.) {film_measure=0.;return;}
                reciprocal_sum+=1./radius;
            }
        }
        film_measure=4./(2.+reciprocal_sum/float(matches));
    }
}
#endif
// Calibrated nominal controls describe the surface at the pixel centre.
struct PathCameraSampleRay {float3 origin;float3 direction;float3 observer;float minimum;float maximum;float3 weight;float film_measure;};
bool path_camera_ray(uint2 pixel,PathSampler sampler,out PathCameraSampleRay result,bool fog_guide=false,bool centre_film=false) {
    result={};
    uint width,height;path_output.GetDimensions(width,height);
    // This pixel's own pixel and lens point. The shared projection carries one
    // pixel jitter and lens offset for all pixels (raster's); move this ray from
    // that camera to the drawn one: clip shifts are NDC offsets, the lens offset
    // translates the eye along the camera axes. lens.x is the sampled aperture radius.
    var weight=float3(1.);
    let centre_control=frame.integrator.x!=0u && (frame.camera_program.z&2u)==0u;
    let camera_sample=centre_control ? float4(.5,.5,0.,0.) : path_camera_sample(sampler);
    let shared=frame.camera_sample;
    var lens=float2(0.);var focus=float2(0.);
    if (frame.lens.x>0.) {
        lens=aperture_point(polar_disk(camera_sample.zw),frame.aperture)*frame.lens.x;
        focus=(lens-shared.zw)*frame.projection.yx/frame.lens.y;
    }
    let eye=float3(frame.view[0].x,frame.view[1].x,frame.view[2].x)*(lens.x-shared.z)+float3(frame.view[0].y,frame.view[1].y,frame.view[2].y)*(lens.y-shared.w);
    var film=camera_sample.xy;
    var film_measure=1.;
#if defined(VORK_MEDIUM_FILM_GUIDE) || defined(VORK_QUEUED_PATH)
#ifdef VORK_MEDIUM_FILM_GUIDE
    fog_guide=true;
#endif
    if(!centre_control && !centre_film && fog_guide && path_settings.clamp.x<=0. && (frame.camera_program.z&2u)==0u && !catcher_enabled)
        medium_film_sample(pixel,float2(width,height),film,eye,focus,sampler,film_measure);
#endif
    let film_offset=(centre_control || centre_film) ? float2(0.) : float2(path_filter_offset(film.x),path_filter_offset(film.y));
    let film_pixel=float2(pixel)+.5+film_offset;
    let ndc=film_pixel/float2(width,height)*float2(2.,-2.)+float2(-1.,1.)+shared.xy-focus;
    // Environment programs observe the actual aperture/view-plane origin.
    // Near clipping bounds scene visibility, not the observer's position.
    float3 camera_origin;float3 camera_direction;
    camera_ray_line(ndc,frame,camera_origin,camera_direction);camera_origin+=eye;
    var direction=camera_direction;
    let forward=-float3(frame.view[0].z,frame.view[1].z,frame.view[2].z);
    let near_distance=frame.params.x/dot(direction,forward);
    var camera_min=near_distance;var camera_max=frame.params.y/dot(direction,forward);
    var origin=camera_origin+direction*near_distance;
#ifdef VORK_LIGHT_PATHS
    PathCameraContext ctx;let grid=float2(width,height);
    ctx.film_size=frame.preview_film.x>0. ? frame.preview_film.xy : grid;
    ctx.uv=film_pixel/grid;ctx.lens_sample=camera_sample.zw;ctx.time=frame.scene.x;
    ctx.focus_distance=asfloat(frame.camera_program.w);
    ctx.right=float3(frame.view[0].x,frame.view[1].x,frame.view[2].x);
    ctx.up=float3(frame.view[0].y,frame.view[1].y,frame.view[2].y);
    ctx.forward=-float3(frame.view[0].z,frame.view[1].z,frame.view[2].z);
    ctx.origin=frame.eye.xyz-ctx.right*shared.z-ctx.up*shared.w;
#ifdef VORK_STAGED_CAMERA
    // The frame projection and aperture already contain the selected stock
    // camera's calibration. Only authored cameras replace the projective ray.
    path_wavelength_scale=1.;
    if ((frame.camera_program.z & 8u) != 0u) {
        CameraCall call={};
        call.context=ctx;
        call.base=frame.camera_program.y;

#ifdef VORK_METAL
        call=metal_path_call(frame.camera_program.x-1u,call,vork_table_args);
#else
        CallShader(frame.camera_program.x-1u,call);
#endif
        let ray=call.ray;
#else
    {
        let ray=camera_dispatch(frame.camera_program.x,frame.camera_program.y,ctx);
#endif
        if(!all(isfinite(ray.origin)) || !all(isfinite(ray.direction)) || dot(ray.direction,ray.direction)<=0.
            || !all(isfinite(ray.weight)) || !isfinite(ray.wavelength_scale) || ray.wavelength_scale<=0.
            || !isfinite(ray.t_min) || !isfinite(ray.t_max) || ray.t_min<0. || ray.t_max<ray.t_min) {
            path_boundary_error(REG_CAMERA_RAY_INVALID,frame.camera_program.x);return false;
        }
        direction=normalize(ray.direction);camera_origin=ray.origin;
        camera_min=ray.t_min;camera_max=ray.t_max;
        origin=camera_origin+direction*camera_min;
        path_wavelength_scale=ray.wavelength_scale;
        weight=ray.weight;
    }
    path_sensor_context.uv=ctx.uv;path_sensor_context.time=ctx.time;
    path_sensor_context.wavelength=((frame.camera_program.z&33u)==1u ? REG_SPECTRAL_MIN_NM+REG_SPECTRAL_SPAN_NM*path_wavelength_sample(sampler) : 0.);
    vork_path_wavelength=path_sensor_context.wavelength*path_wavelength_scale;
#endif
#ifdef VORK_PROPAGATION
    origin=camera_origin;
#endif
    result=PathCameraSampleRay(origin,direction,camera_origin,camera_min,camera_max,weight,film_measure);
    return true;
}
#endif
