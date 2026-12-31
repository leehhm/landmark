"""Display helpers; class merging is only for the colored preview."""
from PIL import Image, ImageDraw, ImageFont, ImageOps


def font(size):
    for name in ['DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'arial.ttf']:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def make_overview(output, records, names, colors, hidden):
    # Bounded page size even for a large input directory.
    shown = [i for i in range(len(names)) if i not in hidden]
    for page, offset in enumerate(range(0, len(records), 8), start=1):
        selected = records[offset:offset+8]
        canvas = Image.new('RGB', (960, 190 + len(selected)*348), '#f5f5f5')
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 10), 'FGTBT | 19-class face segmentation', font=font(20), fill='black')
        for j, i in enumerate(shown):
            x, y = 14 + (j % 5)*190, 44 + (j // 5)*24
            draw.rectangle((x, y, x+13, y+13), fill=tuple(int(v) for v in colors[i]))
            draw.text((x+19, y-2), names[i], font=font(13), fill='black')
        for j, title in enumerate(['Input face crop', 'Predicted regions', 'Overlay']):
            draw.text((j*320+14, 155), title, font=font(18), fill='black')
        for row, record in enumerate(selected):
            stem = record['stem']
            y = 190 + row*348
            draw.text((14, y), stem, font=font(13), fill='black')
            for column, suffix in enumerate(['_input.png', '_regions.png', '_overlay.jpg']):
                with Image.open(output / (stem + suffix)) as im:
                    thumb = ImageOps.contain(im.convert('RGB'), (320, 320),
                        method=Image.Resampling.NEAREST if column == 1 else Image.Resampling.LANCZOS)
                    canvas.paste(thumb, (column*320+(320-thumb.width)//2, y+24+(320-thumb.height)//2))
        filename = 'overview.jpg' if page == 1 else f'overview_{page:02d}.jpg'
        canvas.save(output / filename, quality=95)
