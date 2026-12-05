"""Resolve anatomical roles without changing bones, vertex groups or actions."""
import unicodedata


BODY = {0:'Waist',3:'UpperBody',6:'UpperBody1',9:'UpperBody2',12:'Neck',15:'Head',
        13:'Shoulder_L',14:'Shoulder_R',16:'Arm_L',17:'Arm_R',18:'Elbow_L',19:'Elbow_R',
        20:'Wrist_L',21:'Wrist_R'}
for side,start in [('L',22),('R',37)]:
    for finger,stem in enumerate(('IndexFinger','MiddleFinger','LittleFinger','RingFinger','Thumb')):
        for i in range(3):
            BODY[start+finger*3+i]=f'{stem}{i+int(stem!="Thumb")}_{side}'


def normalized(name):
    name=unicodedata.normalize('NFKC',name).split(':')[-1].casefold()
    return ''.join(c for c in name if c.isalnum())


def aliases(role):
    central={'Waist':['腰','Hips','Pelvis'],'UpperBody':['上半身','Spine'],
             'UpperBody1':['上半身1','Spine1','Chest'],'UpperBody2':['上半身2','Spine2','UpperChest'],
             'Head':['頭'],'Neck':['首']}
    if role in central:
        return [role,*central[role]]
    stem,side=role.rsplit('_',1)
    jp,en={'Shoulder':('肩','Shoulder'),'Arm':('腕','Arm'),'Elbow':('ひじ','ForeArm'),
           'Wrist':('手首','Hand')}.get(stem,('',''))
    if not jp:
        digit=int(stem[-1])
        jp,en={'Thumb':('親指','Thumb'),'IndexFinger':('人指','Index'),
               'MiddleFinger':('中指','Middle'),'RingFinger':('薬指','Ring'),
               'LittleFinger':('小指','Pinky')}[stem[:-1]]
        jp+=str(digit)
        en='Hand'+en+str(digit+int(stem.startswith('Thumb')))
    prefix='Left' if side=='L' else 'Right'
    names=[role,jp+'.'+side,('左' if side=='L' else '右')+jp,prefix+en]
    if stem in ('Arm','Elbow'):
        names.extend([prefix+('UpperArm' if stem=='Arm' else 'LowerArm'),
                      ('upper_arm' if stem=='Arm' else 'forearm')+'.'+side])
    return names


def resolve(rig):
    bones=rig.pose.bones
    indexed={}
    for bone in bones:
        indexed.setdefault(normalized(bone.name),[]).append(bone.name)
    overrides=rig.get('mocap_v2_bone_map',{})
    result={}
    for joint,role in BODY.items():
        if role in overrides:
            name=overrides[role]
            if name not in bones:
                raise ValueError(f'{role} 映射的骨骼不存在：{name}')
        elif role in bones:
            name=role
        else:
            name=next((hits[0] for alias in aliases(role) if len(hits:=indexed.get(normalized(alias),[]))==1),None)
        if name is not None:
            if name in result.values():
                raise ValueError(f'{name} 被映射到两个身体部位')
            result[joint]=name
    missing=[BODY[j] for j in (15,16,17) if j not in result]
    if missing:
        raise ValueError('无法识别角色骨骼：'+', '.join(missing)+'。请在角色骨骼映射中指定。')
    return result


def eye_bones(rig):
    """Resolve a binocular pair by standard role, explicit mapping, or MMD metadata."""
    eyes = {}
    bones = rig.pose.bones
    for side, english, japanese in [('L', 'left', '左目'), ('R', 'right', '右目')]:
        role = 'Eye_' + side
        override = rig.get('mocap_v2_bone_map', {}).get(role)
        if override is not None:
            if override not in bones:
                raise ValueError(f'{role} 映射的骨骼不存在：{override}')
            eyes[side] = bones[override]
        elif role in bones:
            eyes[side] = bones[role]
        else:
            names = {normalized(n) for n in (role, side+'Eye', english+'Eye', 'Eye'+english, japanese, '目.'+side)}
            matches = [b for b in bones if normalized(b.name) in names or
                       getattr(getattr(b, 'mmd_bone', None), 'name_j', '') == japanese]
            if len(matches) != 1:
                return {}
            eyes[side] = matches[0]
    return eyes if eyes['L'] != eyes['R'] else {}


def detailed(rig,mapping):
    return mapping==BODY and all(n in rig.pose.bones for n in (
        'Eye_L','Eye_R','Eyes','LowerBody','Knee_L','Knee_R','Ankle_L','Ankle_R'))
